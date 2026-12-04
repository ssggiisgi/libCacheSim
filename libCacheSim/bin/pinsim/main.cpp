// pinsim: replay a cloud OLAP request log with pin/unpin, as the LARA simulator
// (cloud-olap-cache-experiments, tests/measure_replacement_algorithm_hit_ratio.cpp) does.
//
// Input CSV: "request_type,obj_id,size" with a header; request_type 0 = access
// (the object is pinned until its matching unpin), 1 = unpin.
//   access: hit -> pin count + 1, miss -> evict unpinned objects, insert pinned
//   unpin : pin count - 1
//   objects larger than uncacheable x cache size are always misses and never cached
//           (their unpins are ignored), as in LARA (uncacheable = 0.9)
// Only accesses are requests. The policy is GDSF-GCA with pin=1 (GDSF-GCA2 with --gca2).
//
// With --no-pin, unpins are skipped, pin is off and nothing is uncacheable except
// objects larger than the cache: the run must then match cachesim on the lcs.
//
// usage: pinsim <trace.csv> <cache size(s): bytes, or a fraction of the working set; a comma list
//               runs every size on one copy of the log, in parallel>
//               [--threads N]       sizes run at once (default: all)
//               [-e gdsf-gca params] [--uncacheable 0.9] [--no-pin] [--name NAME]
//               [--hits-out FILE]   one byte (1 = hit, 0 = miss) per access that reached the
//                                   cache, in order; byte i belongs to cache request i + 1
//                                   (the n_req of the event log)
// output: one CSV line per size, in the order given (header with --header). Caches are freed in
//         the same order after all runs, so per-cache stderr summaries also come in size order.

#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <cstring>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <atomic>
#include <thread>
#include <vector>

#include "libCacheSim/cache.h"
#include "libCacheSim/evictionAlgo.h"
#include "libCacheSim/request.h"

struct Event {  // 16 bytes; an unpin is stored as -size
  uint64_t id;
  int64_t sz;
  bool unpin() const { return sz < 0; }
  int64_t size() const { return sz < 0 ? -sz : sz; }
};

struct Run {
  int64_t cache_size = 0;
  cache_t *cache = nullptr;
  int64_t n_req = 0, n_miss = 0, req_bytes = 0, miss_bytes = 0, n_uncacheable = 0;
  double lat_total = 0, lat_miss = 0;
};

static const double ALPHA = 46.73, BETA = 12.30;  // ms, ms/MiB (LARA eq. 1)

static double latency(int64_t size) { return ALPHA + BETA * (double)size / 1048576.0; }

int main(int argc, char **argv) {
  const char *path = nullptr, *size_arg = nullptr;
  std::string params, name, hits_out;
  double uncacheable = 0.9;
  bool pin = true, header = false, gca2 = false, gca3 = false;
  int n_threads = 0;
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    if (a == "-e" && i + 1 < argc) params = argv[++i];
    else if (a == "--uncacheable" && i + 1 < argc) uncacheable = atof(argv[++i]);
    else if (a == "--no-pin") pin = false;
    else if (a == "--name" && i + 1 < argc) name = argv[++i];
    else if (a == "--header") header = true;
    else if (a == "--hits-out" && i + 1 < argc) hits_out = argv[++i];
    else if (a == "--threads" && i + 1 < argc) n_threads = atoi(argv[++i]);
    else if (a == "--gca2") gca2 = true;  // GDSF-GCA2 instead of GDSF-GCA
    else if (a == "--gca3") gca3 = true;  // GDSF-GCA3 instead of GDSF-GCA
    else if (!path) path = argv[i];
    else if (!size_arg) size_arg = argv[i];
    else { fprintf(stderr, "unknown argument %s\n", argv[i]); return 1; }
  }
  if (!path || !size_arg) {
    fprintf(stderr, "usage: %s <trace.csv> <cache size> [-e params] [--uncacheable 0.9] "
                    "[--no-pin] [--name NAME] [--header] [--gca2] [--gca3]\n", argv[0]);
    return 1;
  }
  if (name.empty()) name = path;

  // read the log; the working set is the sum of the first size of each accessed object
  FILE *f = fopen(path, "r");
  if (!f) { perror(path); return 1; }
  char line[256];
  if (!fgets(line, sizeof line, f) || strncmp(line, "request_type", 12) != 0) {
    fprintf(stderr, "%s: expected header request_type,obj_id,size\n", path);
    return 1;
  }
  std::vector<Event> log;
  {  // count the lines first: an exact reserve avoids the growth copies of a huge vector
    size_t n_lines = 0, k;
    static char buf[1 << 20];
    while ((k = fread(buf, 1, sizeof buf, f)) > 0)
      for (size_t i = 0; i < k; i++) n_lines += buf[i] == '\n';
    log.reserve(n_lines);
    rewind(f);
    if (!fgets(line, sizeof line, f)) return 1;  // header again
  }
  int64_t working_set = 0;
  {
  std::unordered_set<uint64_t> seen;
  while (fgets(line, sizeof line, f)) {
    unsigned type;
    unsigned long long id;
    long long size;
    if (sscanf(line, "%u,%llu,%lld", &type, &id, &size) != 3 || type > 1 || size <= 0) {
      fprintf(stderr, "%s: bad line: %s", path, line);
      return 1;
    }
    if (type == 0 && seen.insert(id).second) working_set += size;
    if (type == 1 && !pin) continue;  // unpins are skipped without pin
    log.push_back({(uint64_t)id, type == 1 ? -(int64_t)size : (int64_t)size});
  }
  fclose(f);
  }  // frees seen

  std::vector<Run> runs;
  for (const char *p = size_arg; *p;) {
    double s = atof(p);
    Run r;
    r.cache_size = s <= 1.0 ? (int64_t)(s * (double)working_set) : (int64_t)s;
    runs.push_back(r);
    p = strchr(p, ',');
    if (!p) break;
    p++;
  }
  if (!pin) uncacheable = 1.0;
  std::string full = params;
  if (pin) full = full.empty() ? "pin=1" : "pin=1," + full;
  auto init_f = gca3 ? GDSF_GCA3_init : gca2 ? GDSF_GCA2_init : GDSF_GCA_init;
  auto unpin_f = gca3 ? GDSF_GCA3_unpin : gca2 ? GDSF_GCA2_unpin : GDSF_GCA_unpin;
  auto blocked_f = gca3 ? GDSF_GCA3_n_evict_blocked : gca2 ? GDSF_GCA2_n_evict_blocked : GDSF_GCA_n_evict_blocked;
  if (!hits_out.empty() && runs.size() != 1) { fprintf(stderr, "--hits-out needs one cache size\n"); return 1; }

  auto simulate = [&](Run &r) {
    double limit = uncacheable * (double)r.cache_size;
    common_cache_params_t cp = default_common_cache_params();
    cp.cache_size = r.cache_size;
    r.cache = init_f(cp, full.empty() ? nullptr : full.c_str());
    cache_t *cache = r.cache;
    FILE *hits_f = hits_out.empty() ? nullptr : fopen(hits_out.c_str(), "wb");
    if (!hits_out.empty() && !hits_f) { perror(hits_out.c_str()); exit(1); }
    request_t *req = new_request();
    for (const Event &e : log) {
      int64_t size = e.size();
      bool big = (double)size > limit;
      if (e.unpin()) {
        if (pin && !big) unpin_f(cache, e.id);
        continue;
      }
      r.n_req++;
      r.req_bytes += size;
      r.lat_total += latency(size);
      bool hit = false;
      if (big) {
        r.n_uncacheable++;
      } else {
        req->obj_id = e.id;
        req->obj_size = size;
        req->clock_time = r.n_req;
        req->valid = true;
        hit = cache->get(cache, req);
        if (hits_f) fputc(hit ? 1 : 0, hits_f);
      }
      if (!hit) {
        r.n_miss++;
        r.miss_bytes += size;
        r.lat_miss += latency(size);
      }
    }
    if (hits_f) fclose(hits_f);
    free_request(req);
  };

  // largest caches first, so the long runs start early
  std::vector<size_t> order(runs.size());
  for (size_t i = 0; i < order.size(); i++) order[i] = i;
  std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return runs[a].cache_size > runs[b].cache_size; });
  int nt = n_threads > 0 ? n_threads : (int)runs.size();
  if (nt > (int)runs.size()) nt = (int)runs.size();
  std::atomic<size_t> next{0};
  std::vector<std::thread> th;
  for (int t = 0; t < nt; t++)
    th.emplace_back([&] {
      for (size_t i; (i = next++) < order.size();) simulate(runs[order[i]]);
    });
  for (auto &t : th) t.join();

  if (header)
    printf("trace,params,pin,cache_size,n_req,miss_ratio,byte_miss_ratio,uhr,latency_miss,"
           "n_uncacheable,n_evict_blocked\n");
  for (Run &r : runs) {
    printf("%s,\"%s\",%d,%lld,%lld,%.6f,%.6f,%.6f,%.6f,%lld,%lld\n", name.c_str(), params.c_str(),
           pin, (long long)r.cache_size, (long long)r.n_req, (double)r.n_miss / r.n_req,
           (double)r.miss_bytes / r.req_bytes, 1 - r.lat_miss / r.lat_total, r.lat_miss / r.lat_total,
           (long long)r.n_uncacheable, (long long)blocked_f(r.cache));
    fflush(stdout);
    r.cache->cache_free(r.cache);  // stderr summaries in size order
    fflush(stderr);
  }
  return 0;
}
