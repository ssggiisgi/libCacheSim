/* GDSF_GCA2: GDSF-GCA with a frequency exponent chosen online by set-dueling
 *
 * Same as GDSF_GCA plus:
 *  1. frequency exponent (freq-exp, beta_f): V(o) = freq^beta_f * cost / size^gamma.
 *     beta_f = 1 is GDSF-GCA, beta_f = 0 drops frequency (GDS-like value).
 *  2. set-dueling over beta_f: objects whose id hashes into a duel-sample fraction are also replayed
 *     in one small shadow GDSF-GCA2 per candidate beta_f (duel-exps, cache size = duel-sample x cache
 *     size, beta_f fixed, same other parameters). Every duel-window sampled requests, the candidate
 *     whose shadow had the lowest miss cost in that window becomes the main cache's beta_f.
 *  3. when beta_f changes, every queued priority is recomputed: K' = K - V_old + V_new (the clock part
 *     of K, i.e. the object's age, is kept; only the value part changes).
 *  4. duel-exps=off (or a single candidate) turns dueling off; with freq-exp=1 this is exactly GDSF_GCA.
 * Miss cost for dueling: latency L(o) with cost=latency, bytes with gamma=0, otherwise 1 per object.
 */

#include <cassert>
#include <list>
#include <vector>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include "abstractRank.hpp"

namespace eviction {

//ghost entry
struct ghost_entry2 {
  double slack_norm;
  int64_t bytes_admitted_at_evict;
  int64_t obj_size;
  double fr_evict;   //축출될 때의 freq (resurrection용, 식 14)
};

class GDSF_GCA2 : public abstractRank {
 public:
  GDSF_GCA2() = default;

  double clock = 0.0;          // clock base + rho(max - clock base)
  double rho = 1.0;            // rho 초기 값

  double clock_base = 0.0;
  double max_evicted_key = 0.0;
  int64_t n_evicted_in_epi = 0;

  double log_rho = 0.0;
  int64_t bytes_admitted = 0; //전역 시간 역할
  bool learn=false; //false이면 rho 고정
  //eta : 학습률
  //V(o) = freq(o)^beta_f * cost(o) / size(o)^gamma
  //  gamma : size 지수 (1: size로 나눔, 0: size 무시)
  //  cost  : uniform이면 c0 = 1e6, latency이면 L(o) = lat_alpha + lat_beta * size(MiB) [ms]
  double eta = 0.05, w_mem = 1.0, w_burst = 0.25, w_res = 1.0;
  double gamma = 1.0;
  //freq-exp (beta_f): V = freq^beta_f * cost / size^gamma (1 = GDSF-GCA, 0 = no frequency)
  double freq_exp = 1.0;
  //set-dueling over freq_exp (see the header comment)
  bool duel = true;
  std::vector<double> duel_exps{0.0, 0.5, 1.0};  //candidates, "duel-exps=0/0.5/1"
  double duel_sample = 0.1;                      //fraction of object ids replayed in the shadows
  int64_t duel_window = 10000;                   //sampled requests per decision
  bool is_shadow = false;                        //internal: this cache is a shadow
  std::vector<cache_t *> shadows;                //one shadow per candidate
  std::vector<double> shadow_cost;               //miss cost of each shadow in the current window
  std::vector<int64_t> exp_reqs;                 //main requests served with each candidate
  int64_t duel_n = 0, n_switch = 0;

  bool latency_cost = false;
  //cloud download latency 모델 (LARA 논문 식 1, cloud-olap-cache-experiments의 GDSF-Latency와 같은 상수)
  double lat_alpha = 46.73;  //ms, 요청당 고정 지연
  double lat_beta = 12.30;   //ms/MiB, 전송 지연
  double rho_min = 1e-6, rho_max = 4.0, ghost_ratio = 1.0;

  //resurrection (식 14): ghost hit으로 다시 들어오는 object의 freq를 감쇠해서 복원
  //  freq0 = round(1 + exp(-turns / w_res) * fr_evict), 기본값 끔, learn과 독립
  bool resurrect = false;
  int64_t pending_freq0 = 1;  //get()의 ghost hit에서 계산, 바로 다음 insert()에서 사용 후 1로 되돌림

  //evict-first=1: miss에서 먼저 축출하고, 축출로 갱신된 clock으로 새 object를 넣는다.
  //  LARA 시뮬레이터(cloud-olap-cache-experiments)의 GDSF와 같은 순서. 기본은 삽입 후 축출
  bool evict_first = false;

  //pin (pin=1): LARA 시뮬레이터와 같은 규칙. 접근(삽입, hit)마다 pin 수 +1, GDSF_GCA2_unpin()마다 -1.
  //  pin된 object는 축출하지 않는다. unpin은 외부 driver(bin/pinsim)가 부른다.
  bool pin_mode = false;
  std::unordered_map<obj_id_t, int32_t> pin_count;  //pin 수 > 0인 object만
  bool evict_blocked = false;   //evict()가 pin되지 않은 victim을 못 찾음
  int64_t n_evict_blocked = 0;  //그래서 축출을 멈추고 용량을 넘긴 채 삽입한 횟수

  //ghost list
  std::list<obj_id_t> ghost_lru; //front에 넣고 back에서 축출
  std::unordered_map<obj_id_t, std::pair<ghost_entry2, std::list<obj_id_t>::iterator>> ghost_map;
  int64_t ghost_bytes = 0;
  int64_t ghost_capacity = 0; // cache_size*ghost_ratio
  };
}
////////////////////////////////////// namespace eviction


#ifdef __cplusplus
extern "C" {
#endif

cache_t *GDSF_GCA2_init(const common_cache_params_t ccache_params,
                   const char *params);
static void GDSF_GCA2_free(cache_t *cache);
static bool GDSF_GCA2_get(cache_t *cache, const request_t *req);

static cache_obj_t *GDSF_GCA2_find(cache_t *cache, const request_t *req,
                              bool update_cache);
static cache_obj_t *GDSF_GCA2_insert(cache_t *cache, const request_t *req);
static cache_obj_t *GDSF_GCA2_to_evict(cache_t *cache, const request_t *req);
static void GDSF_GCA2_evict(cache_t *cache, const request_t *req);

static bool GDSF_GCA2_remove(cache_t *cache, obj_id_t obj_id);

///////////////////////////////////////////////////
//parameter parsing
///////////////////////////////////////////////////
static void GDSF_GCA2_parse_params(cache_t *cache, const char *params) {
  auto *gdsf = reinterpret_cast<eviction::GDSF_GCA2 *>(cache->eviction_params);
  if (params == nullptr || params[0] == '\0') return;

  char *params_str = strdup(params);
  char *to_free = params_str;

  while (params_str != nullptr && params_str[0] != '\0') {
    char *key = strsep(&params_str, "=");
    char *value = strsep(&params_str, ",");
    while (params_str != nullptr && *params_str == ' ') params_str++;
    if (value == nullptr || value[0] == '\0')
      ERROR("GDSF_GCA2: missing value for %s\n", key);

    if      (strcasecmp(key, "rho") == 0)         gdsf->rho = strtod(value, nullptr);
    else if (strcasecmp(key, "learn") == 0)       gdsf->learn = (atoi(value) != 0);
    else if (strcasecmp(key, "eta") == 0)         gdsf->eta = strtod(value, nullptr);
    else if (strcasecmp(key, "w-mem") == 0)       gdsf->w_mem = strtod(value, nullptr);
    else if (strcasecmp(key, "w-burst") == 0)     gdsf->w_burst = strtod(value, nullptr);
    else if (strcasecmp(key, "w-res") == 0)       gdsf->w_res = strtod(value, nullptr);
    else if (strcasecmp(key, "resurrect") == 0)   gdsf->resurrect = (atoi(value) != 0);
    else if (strcasecmp(key, "pin") == 0)         gdsf->pin_mode = (atoi(value) != 0);
    else if (strcasecmp(key, "evict-first") == 0) gdsf->evict_first = (atoi(value) != 0);
    else if (strcasecmp(key, "rho-min") == 0)     gdsf->rho_min = strtod(value, nullptr);
    else if (strcasecmp(key, "rho-max") == 0)     gdsf->rho_max = strtod(value, nullptr);
    else if (strcasecmp(key, "ghost-ratio") == 0) gdsf->ghost_ratio = strtod(value, nullptr);
    else if (strcasecmp(key, "gamma") == 0)       gdsf->gamma = strtod(value, nullptr);
    else if (strcasecmp(key, "cost") == 0) {
      if      (strcasecmp(value, "uniform") == 0) gdsf->latency_cost = false;
      else if (strcasecmp(value, "latency") == 0) gdsf->latency_cost = true;
      else { ERROR("GDSF_GCA2: cost must be uniform or latency, got %s\n", value); }
    }
    else if (strcasecmp(key, "lat-alpha") == 0)   gdsf->lat_alpha = strtod(value, nullptr);
    else if (strcasecmp(key, "lat-beta") == 0)    gdsf->lat_beta = strtod(value, nullptr);
    else if (strcasecmp(key, "freq-exp") == 0)    gdsf->freq_exp = strtod(value, nullptr);
    else if (strcasecmp(key, "duel-exps") == 0) {
      gdsf->duel_exps.clear();
      if (strcasecmp(value, "off") == 0) {
        gdsf->duel = false;
      } else {  //candidates separated by '/', e.g. 0/0.5/1 (',' separates parameters)
        char *v = strdup(value), *rest = v, *tok;
        while ((tok = strsep(&rest, "/")) != nullptr)
          if (tok[0] != '\0') gdsf->duel_exps.push_back(strtod(tok, nullptr));
        free(v);
      }
    }
    else if (strcasecmp(key, "duel-sample") == 0) gdsf->duel_sample = strtod(value, nullptr);
    else if (strcasecmp(key, "duel-window") == 0) gdsf->duel_window = atoll(value);
    else if (strcasecmp(key, "shadow") == 0)      gdsf->is_shadow = (atoi(value) != 0);
    else ERROR("GDSF_GCA2 does not have parameter %s\n", key);
    }
  free(to_free);

  // 범위 검사는 모든 키를 다 읽은 뒤에
  if (gdsf->learn) {
    if (gdsf->rho_min <= 0 || gdsf->rho_min > gdsf->rho_max)
      ERROR("GDSF_GCA2: need 0 < rho-min <= rho-max\n");
    if (gdsf->rho < gdsf->rho_min || gdsf->rho > gdsf->rho_max)
      ERROR("GDSF_GCA2: with learn=1, rho must be in [rho-min, rho-max]\n");
  } else if (gdsf->rho < 0) {
    ERROR("GDSF_GCA2: rho must be >= 0\n");
  }
  if (gdsf->eta < 0 || gdsf->w_mem <= 0 || gdsf->w_burst <= 0 || gdsf->ghost_ratio < 0)
    ERROR("GDSF_GCA2: invalid eta / w-mem / w-burst / ghost-ratio\n");
  if (gdsf->w_res <= 0)
    ERROR("GDSF_GCA2: w-res must be > 0\n");
  if (gdsf->gamma < 0)
    ERROR("GDSF_GCA2: gamma must be >= 0\n");
  if (gdsf->lat_alpha < 0 || gdsf->lat_beta < 0 || gdsf->lat_alpha + gdsf->lat_beta <= 0)
    ERROR("GDSF_GCA2: need lat-alpha >= 0, lat-beta >= 0, not both 0\n");
  if (gdsf->freq_exp < 0) ERROR("GDSF_GCA2: freq-exp must be >= 0\n");
  if (gdsf->duel_sample <= 0 || gdsf->duel_sample > 1) ERROR("GDSF_GCA2: duel-sample must be in (0, 1]\n");
  if (gdsf->duel_window <= 0) ERROR("GDSF_GCA2: duel-window must be > 0\n");
  for (double e : gdsf->duel_exps)
    if (e < 0) ERROR("GDSF_GCA2: duel-exps must be >= 0\n");
}
/////////////////////////////////////////////////

//////////////////////////////
//ghost erase / insert
//////////////////////////////
static void ghost_erase(eviction::GDSF_GCA2 *g, decltype(g->ghost_map)::iterator it){
  g->ghost_bytes -= it->second.first.obj_size;
  g->ghost_lru.erase(it->second.second);
  g->ghost_map.erase(it);
}

static void ghost_insert(eviction::GDSF_GCA2 *g, obj_id_t id, const eviction::ghost_entry2 &e){
  //이미 ghost에 있으면 먼저 제거. cachesim에서는 일어나지 않는다: 캐시에 들어오는 길(get의 miss)이
  //삽입 전에 ghost entry를 지우므로 캐시에 있는 id는 ghost에 없다. insert를 직접 부르는 경우 대비
  auto old = g->ghost_map.find(id);
  if (old != g->ghost_map.end()) ghost_erase(g, old);

  g->ghost_lru.push_front(id);
  g->ghost_map[id] = {e, g->ghost_lru.begin()};
  g->ghost_bytes += e.obj_size;
  //ghost list 넘치면 축출
  while (g->ghost_bytes > g->ghost_capacity && !g->ghost_lru.empty())
    ghost_erase(g, g->ghost_map.find(g->ghost_lru.back()));
}

////////////////////////////////
//gca_value V(o)
////////////////////////////////
static inline double gca_value(const eviction::GDSF_GCA2 *g, double freq, int64_t size){
  if (g->freq_exp != 1.0) freq = pow(freq, g->freq_exp);  //freq^beta_f
  //cost(o): uniform이면 c0 = 1e6, latency이면 L(o) [ms]
  double cost = g->latency_cost
                    ? g->lat_alpha + g->lat_beta * ((double)size / 1024 / 1024)
                    : 1.0e6;
  if (g->gamma == 1.0) return (double)freq * cost / size;  //OHR, Latency
  if (g->gamma == 0.0) return (double)freq * cost;         //BHR
  return (double)freq * cost / pow((double)size, g->gamma);
}

//축출 episode가 끝난 뒤 clock 갱신 (축출이 없었으면 그대로)
static void gca_episode_clock(eviction::GDSF_GCA2 *gdsf) {
  if (gdsf->n_evicted_in_epi <= 0) return;
  double rho = gdsf->learn ? exp(gdsf->log_rho) : gdsf->rho;
  double delta = std::max(0.0, gdsf->max_evicted_key - gdsf->clock_base); //delta는 항상 0이상 -> clock이 항상 증가
  gdsf->clock = gdsf->clock_base + rho * delta;
}

//////////////////////////////////////////////////
//set-dueling
//////////////////////////////////////////////////
//objects in the duel sample: a fixed hash of the id (splitmix64), so the same objects every time
static inline bool gca2_sampled(const eviction::GDSF_GCA2 *g, obj_id_t id) {
  uint64_t z = (uint64_t)id + 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  z ^= z >> 31;
  return (double)(z % 1000000) < g->duel_sample * 1e6;
}

//change the main cache's beta_f and recompute every queued priority:
//K = (clock at the last access) + V, so K' = K - V_old + V_new keeps the age part and swaps the value part
static void gca2_set_freq_exp(eviction::GDSF_GCA2 *g, double e) {
  double old = g->freq_exp;
  std::set<eviction::pq_node_type> npq;
  for (const auto &n : g->pq) {
    double f = (double)n.obj->freq;
    g->freq_exp = old;
    double v_old = gca_value(g, f, n.obj->obj_size);
    g->freq_exp = e;
    double v_new = gca_value(g, f, n.obj->obj_size);
    eviction::pq_node_type m = n;
    m.priority = n.priority - v_old + v_new;
    npq.insert(m);
    g->pq_map[n.obj] = m;
  }
  g->pq.swap(npq);
  g->freq_exp = e;
  g->n_switch++;
}

//one main request: replay it in every shadow if sampled; every duel_window sampled requests, adopt
//the candidate whose shadow had the lowest miss cost in that window
static void gca2_duel_step(eviction::GDSF_GCA2 *g, const request_t *req) {
  if (!gca2_sampled(g, req->obj_id)) return;
  double c = g->latency_cost ? g->lat_alpha + g->lat_beta * ((double)req->obj_size / 1024 / 1024)
                             : (g->gamma == 0.0 ? (double)req->obj_size : 1.0);
  for (size_t k = 0; k < g->shadows.size(); k++) {
    cache_t *sh = g->shadows[k];
    if (!sh->get(sh, req)) g->shadow_cost[k] += c;
  }
  if (++g->duel_n % g->duel_window == 0) {
    size_t best = 0;
    for (size_t k = 1; k < g->shadow_cost.size(); k++)
      if (g->shadow_cost[k] < g->shadow_cost[best]) best = k;
    std::fill(g->shadow_cost.begin(), g->shadow_cost.end(), 0.0);
    if (g->duel_exps[best] != g->freq_exp) gca2_set_freq_exp(g, g->duel_exps[best]);
  }
}
//////////////////////////////////////////////////

/**
 * @brief initialize the cache
 *
 * @param ccache_params some common cache parameters
 * @param params cache specific parameters, see parse_params
 */
cache_t *GDSF_GCA2_init(const common_cache_params_t ccache_params,
                   const char *params) {
  cache_t *cache = cache_struct_init("GDSF_GCA2", ccache_params, params);
  cache->eviction_params = reinterpret_cast<void *>(new eviction::GDSF_GCA2);
  GDSF_GCA2_parse_params(cache, params);

  auto *gdsf = reinterpret_cast<eviction::GDSF_GCA2 *>(cache->eviction_params);

  gdsf->log_rho = log(gdsf->rho);
  gdsf->ghost_capacity = (int64_t)(ccache_params.cache_size * gdsf->ghost_ratio);
  if (gdsf->is_shadow || gdsf->duel_exps.size() < 2) gdsf->duel = false;
  if (gdsf->duel) {
    //shadow parameters: this cache's own, minus dueling, plus a fixed beta_f
    std::string base;
    if (params != nullptr) {
      char *v = strdup(params), *rest = v, *tok;
      while ((tok = strsep(&rest, ",")) != nullptr) {
        while (*tok == ' ') tok++;
        if (tok[0] == '\0') continue;
        std::string kv(tok), key = kv.substr(0, kv.find('='));
        if (key == "freq-exp" || key.rfind("duel-", 0) == 0 || key == "shadow") continue;
        base += kv + ",";
      }
      free(v);
    }
    common_cache_params_t sp = ccache_params;
    sp.cache_size = std::max<int64_t>(1, (int64_t)(ccache_params.cache_size * gdsf->duel_sample));
    for (double e : gdsf->duel_exps) {
      char buf[64];
      snprintf(buf, sizeof(buf), "freq-exp=%.17g,shadow=1", e);
      std::string sp_str = base + buf;
      gdsf->shadows.push_back(GDSF_GCA2_init(sp, sp_str.c_str()));
    }
    gdsf->shadow_cost.assign(gdsf->duel_exps.size(), 0.0);
    gdsf->exp_reqs.assign(gdsf->duel_exps.size(), 0);
  }

  cache->cache_init = GDSF_GCA2_init;
  cache->cache_free = GDSF_GCA2_free;
  cache->get = GDSF_GCA2_get;
  cache->find = GDSF_GCA2_find;
  cache->insert = GDSF_GCA2_insert;
  cache->evict = GDSF_GCA2_evict;
  cache->to_evict = GDSF_GCA2_to_evict;
  cache->remove = GDSF_GCA2_remove;

  if (ccache_params.consider_obj_metadata) {
    // freq + priority
    cache->obj_md_size = 8;
  } else {
    cache->obj_md_size = 0;
  }

  return cache;
}

/**
 * free resources used by this cache. The main cache prints a dueling summary to stderr.
 */
static void GDSF_GCA2_free(cache_t *cache) {
  auto *gdsf = reinterpret_cast<eviction::GDSF_GCA2 *>(cache->eviction_params);
  if (gdsf->duel) {
    int64_t tot = 0;
    for (auto n : gdsf->exp_reqs) tot += n;
    fprintf(stderr, "GDSF_GCA2 duel: freq-exp candidates");
    for (size_t k = 0; k < gdsf->duel_exps.size(); k++)
      fprintf(stderr, " %g:%.1f%%", gdsf->duel_exps[k], tot ? 100.0 * gdsf->exp_reqs[k] / tot : 0.0);
    fprintf(stderr, " (share of requests), switches %lld, final freq-exp %g\n",
            (long long)gdsf->n_switch, gdsf->freq_exp);
    for (cache_t *sh : gdsf->shadows) sh->cache_free(sh);
  }
  delete gdsf;
  cache_struct_free(cache);
}

/**
 * @brief user facing API: one request
 * @return true if cache hit, false if cache miss
 */
static bool GDSF_GCA2_get(cache_t *cache, const request_t *req) {
  auto *gdsf = reinterpret_cast<eviction::GDSF_GCA2 *>(cache->eviction_params);
  if (gdsf->duel) {
    gca2_duel_step(gdsf, req);
    for (size_t k = 0; k < gdsf->duel_exps.size(); k++)
      if (gdsf->duel_exps[k] == gdsf->freq_exp) gdsf->exp_reqs[k]++;
  }
  cache_obj_t *obj = cache->find(cache, req, true);
  bool hit = (obj != NULL);

  //cache miss
  if (!hit && cache->can_insert(cache, req)) {
    //ghost look up
    auto it = gdsf->ghost_map.find(req->obj_id);
    //ghost에서 발견됨 -> rho 업데이트
    if (it != gdsf->ghost_map.end()){
      const eviction::ghost_entry2 &e = it->second.first;
      double turns = (double)(gdsf->bytes_admitted - e.bytes_admitted_at_evict)/ cache->cache_size;
      if (gdsf->learn){
        double s = std::min(1.0, std::max(0.0, e.slack_norm));
        double g = 2.0 * s -1.0; //s가 0이면 -1(aging 늦추기), s가 1이면 1(aging 강하게)
        double w = exp(-turns / gdsf->w_mem); //금방 재요청된건지 아닌지 표현
        if (g > 0) g *= exp(-turns / gdsf->w_burst); //g>0일때 한참 뒤에 재요청된 item의 영향 작게
        gdsf->log_rho += gdsf->eta *w *g;
        gdsf->log_rho = std::clamp(gdsf->log_rho, log(gdsf->rho_min), log(gdsf->rho_max));
      }
      //resurrection: 금방 돌아올수록 축출 당시 freq를 많이 돌려줌 (식 14, 반올림)
      if (gdsf->resurrect) {
        double f0 = 1.0 + exp(-turns / gdsf->w_res) * e.fr_evict;
        gdsf->pending_freq0 = std::max<int64_t>(1, llround(f0));
      }
      ghost_erase(gdsf,it);
    }
    //축출 episode: incoming만큼 자리가 날 때까지 축출하고, 끝나면 clock을 한 번 갱신한다
    auto episode = [&](int64_t incoming) {
      gdsf->clock_base = gdsf->clock;
      gdsf->n_evicted_in_epi = 0;
      gdsf->evict_blocked = false;
      while (cache->get_occupied_byte(cache) + incoming > cache->cache_size) {
        cache->evict(cache, req);
        if (gdsf->evict_blocked) {  //남은 object가 모두 pin됨: 용량을 넘긴 채 둔다
          gdsf->n_evict_blocked++;
          break;
        }
      }
      gca_episode_clock(gdsf);
    };
    if (gdsf->evict_first) {  //먼저 축출하고 갱신된 clock으로 삽입 (LARA 시뮬레이터와 같은 순서)
      episode(req->obj_size);
      cache->insert(cache, req);
    } else {                  //삽입한 뒤 축출 (기본, libCacheSim GDSF와 같은 순서)
      cache->insert(cache, req);
      episode(0);
    }
  }
  //cache보다 큰 object는 넣지 않는다

  DEBUG_ASSERT((int64_t)gdsf->pq.size() == cache->n_obj);
  DEBUG_ASSERT((int64_t)gdsf->pq_map.size() == cache->n_obj);

  return hit;
}

// ***********************************************************************
// ****       developer facing APIs (used by cache developer)         ****
// ***********************************************************************

static cache_obj_t *GDSF_GCA2_find(cache_t *cache, const request_t *req,
                              bool update_cache) {
  cache->n_req += 1;

  auto *gdsf = reinterpret_cast<eviction::GDSF_GCA2 *>(cache->eviction_params);
  cache_obj_t *obj = cache_find_base(cache, req, update_cache);
  /* this does not consider object size change */
  if (obj != nullptr && update_cache) {
    /* frequency is updated in cache_find_base */
    if (gdsf->pin_mode) gdsf->pin_count[obj->obj_id]++;

    auto node = gdsf->pq_map[obj];
    gdsf->pq.erase(node);

    double pri = gdsf->clock + gca_value(gdsf, (double)obj->freq, obj->obj_size);
    eviction::pq_node_type new_node = {obj, pri, cache->n_req};
    gdsf->pq.insert(new_node);
    gdsf->pq_map[obj] = new_node;
  }

  return obj;
}

//insert: 일단 insert하고 넘치는 부분을 evict (gdsf와 같은 동작, evict-first=1이면 반대)
static cache_obj_t *GDSF_GCA2_insert(cache_t *cache, const request_t *req) {
  auto *gdsf = reinterpret_cast<eviction::GDSF_GCA2 *>(cache->eviction_params);

  cache_obj_t *obj = cache_insert_base(cache, req);
  DEBUG_ASSERT(obj != nullptr);
  obj->freq = gdsf->pending_freq0;  //보통 1, resurrect=1이고 ghost hit이었으면 freq0
  gdsf->pending_freq0 = 1;
  gdsf->bytes_admitted += obj->obj_size;
  if (gdsf->pin_mode) gdsf->pin_count[obj->obj_id] = 1;

  double pri = gdsf->clock + gca_value(gdsf, (double)obj->freq, obj->obj_size);
  eviction::pq_node_type new_node = {obj, pri, cache->n_req};
  auto r = gdsf->pq.insert(new_node);
  DEBUG_ASSERT(r.second);
  gdsf->pq_map[obj] = new_node;

  return obj;
}

static cache_obj_t *GDSF_GCA2_to_evict(cache_t *cache, const request_t *req) {
  auto *gdsf = reinterpret_cast<eviction::GDSF_GCA2 *>(cache->eviction_params);
  eviction::pq_node_type p = gdsf->peek_lowest_score(); //victim 선택
  return p.obj;
}

static void GDSF_GCA2_evict(cache_t *cache, const request_t *req) {
  auto *gdsf = reinterpret_cast<eviction::GDSF_GCA2 *>(cache->eviction_params);
  eviction::pq_node_type p;
  if (!gdsf->pin_mode) {
    p = gdsf->pop_lowest_score(); //victim 축출
  } else {  //K가 가장 작은 object부터 보면서 pin되지 않은 첫 object를 축출
    auto it = gdsf->pq.begin();
    while (it != gdsf->pq.end() && gdsf->pin_count.count(it->obj->obj_id)) ++it;
    if (it == gdsf->pq.end()) {
      gdsf->evict_blocked = true;
      return;
    }
    p = *it;
    gdsf->pq_map.erase(it->obj);
    gdsf->pq.erase(it);
  }
  // episode내에서 max_evicted_key 값, 총 victim 수 갱신
  if(gdsf->n_evicted_in_epi ==0 || p.priority > gdsf->max_evicted_key){
    gdsf-> max_evicted_key = p.priority;
  }
  gdsf->n_evicted_in_epi ++ ;

  double fr = (double)p.obj->freq;
  double V = gca_value(gdsf, fr, p.obj->obj_size);
  //(p.priority - gdsf->clock_base) = V(p) − (그 뒤로 clock이 오른 양)
  double slack = (p.priority - gdsf->clock_base)/ (V+1e-12);
  ghost_insert(gdsf, p.obj->obj_id, {slack, gdsf->bytes_admitted, p.obj->obj_size, fr});

  cache_remove_obj_base(cache, p.obj, true); //cache에서 삭제
}

static bool GDSF_GCA2_remove(cache_t *cache, obj_id_t obj_id) {
  auto *gdsf = reinterpret_cast<eviction::GDSF_GCA2 *>(cache->eviction_params);
  return gdsf->remove(cache, obj_id);
}

/**
 * @brief pin=1에서 외부 driver(bin/pinsim)가 trace의 unpin 사건마다 부른다.
 * object의 pin 수를 1 줄이고, 0이 되면 다시 축출 후보가 된다.
 * pin되지 않은 object를 unpin하면 trace나 driver가 잘못된 것이므로 멈춘다.
 */
void GDSF_GCA2_unpin(cache_t *cache, obj_id_t obj_id) {
  auto *gdsf = reinterpret_cast<eviction::GDSF_GCA2 *>(cache->eviction_params);
  if (gdsf->duel && gca2_sampled(gdsf, obj_id))
    for (cache_t *sh : gdsf->shadows) GDSF_GCA2_unpin(sh, obj_id);
  auto it = gdsf->pin_count.find(obj_id);
  if (!gdsf->pin_mode || it == gdsf->pin_count.end()) {
    //a shadow is smaller than the main cache, so it may not have admitted the object at all
    if (gdsf->is_shadow) return;
    ERROR("GDSF_GCA2: unpin of object %llu that is not pinned\n", (unsigned long long)obj_id);
  }
  if (--it->second == 0) gdsf->pin_count.erase(it);
}

/** @brief 남은 object가 모두 pin되어 용량을 넘긴 채 삽입한 횟수 (pin=1) */
int64_t GDSF_GCA2_n_evict_blocked(const cache_t *cache) {
  return reinterpret_cast<const eviction::GDSF_GCA2 *>(cache->eviction_params)->n_evict_blocked;
}


#ifdef __cplusplus
}
#endif
