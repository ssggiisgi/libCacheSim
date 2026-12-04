/* GDSF_GCA3 (S3): GDSF-GCA2 with the set-dueling fixes
 *
 * Same frame as GDSF_GCA2: V(o) = freq^beta_f * cost / size^gamma, one learned scalar rho (ghost slack),
 * resurrection, and the frequency exponent beta_f chosen online by set-dueling. Objects whose id hashes
 * into the duel sample are also replayed in one small shadow cache per candidate; every duel-window
 * sampled requests the main cache follows the candidate with the lowest smoothed shadow miss cost.
 *
 * Candidates (fixed):
 *   0: beta_f = 0,   rho = 1 fixed, no resurrection  -> GDS
 *   1: beta_f = 0.5, rho learned,   own resurrection
 *   2: beta_f = 1,   rho learned,   own resurrection -> GDSF-GCA
 *
 * Changes from GDSF_GCA2 (gishin/gdsf-gca/docs/S3-design.md section 2):
 *  1. shadow size floor: the shadows are built when the main cache first fills, with
 *     duel-sample = clamp(shadow-min / objects in the cache, duel-sample, 1)
 *  2. score smoothing: score = duel-smooth * score + window cost
 *  3. rho adoption: on a switch to a learned-rho candidate the main cache takes that shadow's recent
 *     average log rho (EMA, weight 1/1000); it does not learn rho while it follows the GDS candidate
 *  4. rekey: on a switch every queued object gets K' = C_k(t_last) + V_new, where C_k(t) is shadow k's
 *     clock at main request t (sampled every 256 requests, linear in between)
 *  5. the beta_f = 0 candidate is GDS itself (rho = 1, no resurrection)
 *  6. warm start: at the first fill the shadows get the sampled objects with their freq, pin count and
 *     last access, i.e. the state they would have had if they had run from the start
 * Ablation options (defaults = S3):
 *   duel-cands=e:r:s/...  candidate list: beta_f : rho (L = learned, number = fixed) : resurrection (0/1, - = own);
 *                         duel-cands=off disables dueling (plain GDSF-GCA with this cache's learn/resurrect)
 *   shadow-min=0 (no shadow size floor), duel-smooth=0 (last window only), duel-adopt-rho=0 (keep and keep
 *   learning the main cache's own rho), duel-rekey=0 (swap V only on a switch), duel-warm=0 (empty shadows)
 *   duel-seed=N: salt of the duel-sample hash (0 = the original sample)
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
struct ghost_entry3 {
  double slack_norm;
  int64_t bytes_admitted_at_evict;
  int64_t obj_size;
  double fr_evict;   //축출될 때의 freq (resurrection용, 식 14)
};

class GDSF_GCA3 : public abstractRank {
 public:
  GDSF_GCA3() = default;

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
  //freq-exp (beta_f): set by the dueling; given explicitly only to the shadows
  double freq_exp = 1.0;

  //set-dueling (see the header comment)
  bool duel = true;                              //false in the shadows
  double duel_sample = 0.1;                      //fraction of object ids replayed in the shadows (floor)
  int64_t duel_window = 10000;                   //sampled requests per decision
  int64_t shadow_min = 10000;                    //objects per shadow (fix 1)
  double duel_smooth = 0.97;                     //score smoothing (fix 2)
  bool adopt_rho = true;                         //duel-adopt-rho (fix 3)
  bool rekey_on = true;                          //duel-rekey (fix 4)
  bool warm_on = true;                           //duel-warm (fix 6)
  uint64_t duel_seed = 0;                        //duel-seed: salt of the sample hash
  std::string duel_cands;                        //duel-cands (empty: the default 3 candidates)
  bool is_shadow = false;                        //internal: this cache is a shadow
  static constexpr int64_t hist_every = 256;     //shadow clock sampling for rekey (fix 4)
  static constexpr double adopt_avg_n = 1000;    //EMA weight of log rho for adoption (fix 3)
  std::vector<double> cand_exp{0.0, 0.5, 1.0};   //candidate beta_f
  std::vector<double> cand_rho{1.0, -1.0, -1.0}; //>= 0: fixed rho, -1: learned (own) rho
  std::vector<int> cand_res{0, -1, -1};          //resurrection: 0/1, -1: own
  std::vector<cache_t *> shadows;                //one shadow per candidate
  std::vector<double> shadow_cost;               //miss cost of each shadow in the current window
  std::vector<double> shadow_score;              //smoothed miss cost
  std::vector<double> shadow_total;              //miss cost of each shadow over the whole run
  std::vector<int64_t> exp_reqs;                 //main requests served with each candidate
  std::vector<std::vector<std::pair<int64_t, double>>> clock_hist;  //per shadow: (main n_req, clock)
  double sampled_total = 0;                      //cost of all sampled requests (normaliser)
  bool own_resurrect = false;                    //resurrect as configured (candidates may override)
  int cur_cand = -1;                             //candidate the main cache follows (-1: none yet)
  double fixed_rho = -1.0;                       //>= 0: the main cache's clock uses this rho
  double log_rho_avg = 0.0;                      //EMA of log rho (fix 3)
  int64_t warm_objs = 0, warm_evicted = 0;       //copied into each shadow / evicted right after the copy
  std::string shadow_base;                       //shadow parameters (this cache's, minus dueling)
  common_cache_params_t shadow_cparams;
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

  //pin (pin=1): LARA 시뮬레이터와 같은 규칙. 접근(삽입, hit)마다 pin 수 +1, GDSF_GCA3_unpin()마다 -1.
  //  pin된 object는 축출하지 않는다. unpin은 외부 driver(bin/pinsim)가 부른다.
  bool pin_mode = false;
  std::unordered_map<obj_id_t, int32_t> pin_count;  //pin 수 > 0인 object만
  bool evict_blocked = false;   //evict()가 pin되지 않은 victim을 못 찾음
  int64_t n_evict_blocked = 0;  //그래서 축출을 멈추고 용량을 넘긴 채 삽입한 횟수

  //ghost list
  std::list<obj_id_t> ghost_lru; //front에 넣고 back에서 축출
  std::unordered_map<obj_id_t, std::pair<ghost_entry3, std::list<obj_id_t>::iterator>> ghost_map;
  int64_t ghost_bytes = 0;
  int64_t ghost_capacity = 0; // cache_size*ghost_ratio
  };
}
////////////////////////////////////// namespace eviction


#ifdef __cplusplus
extern "C" {
#endif

cache_t *GDSF_GCA3_init(const common_cache_params_t ccache_params,
                   const char *params);
static void GDSF_GCA3_free(cache_t *cache);
static bool GDSF_GCA3_get(cache_t *cache, const request_t *req);

static cache_obj_t *GDSF_GCA3_find(cache_t *cache, const request_t *req,
                              bool update_cache);
static cache_obj_t *GDSF_GCA3_insert(cache_t *cache, const request_t *req);
static cache_obj_t *GDSF_GCA3_to_evict(cache_t *cache, const request_t *req);
static void GDSF_GCA3_evict(cache_t *cache, const request_t *req);

static bool GDSF_GCA3_remove(cache_t *cache, obj_id_t obj_id);

///////////////////////////////////////////////////
//parameter parsing
///////////////////////////////////////////////////
static void GDSF_GCA3_parse_params(cache_t *cache, const char *params) {
  auto *gdsf = reinterpret_cast<eviction::GDSF_GCA3 *>(cache->eviction_params);
  if (params == nullptr || params[0] == '\0') return;

  char *params_str = strdup(params);
  char *to_free = params_str;

  while (params_str != nullptr && params_str[0] != '\0') {
    char *key = strsep(&params_str, "=");
    char *value = strsep(&params_str, ",");
    while (params_str != nullptr && *params_str == ' ') params_str++;
    if (value == nullptr || value[0] == '\0')
      ERROR("GDSF_GCA3: missing value for %s\n", key);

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
      else { ERROR("GDSF_GCA3: cost must be uniform or latency, got %s\n", value); }
    }
    else if (strcasecmp(key, "lat-alpha") == 0)   gdsf->lat_alpha = strtod(value, nullptr);
    else if (strcasecmp(key, "lat-beta") == 0)    gdsf->lat_beta = strtod(value, nullptr);
    else if (strcasecmp(key, "freq-exp") == 0)    gdsf->freq_exp = strtod(value, nullptr);
    else if (strcasecmp(key, "shadow-min") == 0) gdsf->shadow_min = atoll(value);
    else if (strcasecmp(key, "duel-smooth") == 0) gdsf->duel_smooth = strtod(value, nullptr);
    else if (strcasecmp(key, "duel-sample") == 0) gdsf->duel_sample = strtod(value, nullptr);
    else if (strcasecmp(key, "duel-window") == 0) gdsf->duel_window = atoll(value);
    else if (strcasecmp(key, "duel-cands") == 0)  gdsf->duel_cands = value;
    else if (strcasecmp(key, "duel-adopt-rho") == 0) gdsf->adopt_rho = atoi(value) != 0;
    else if (strcasecmp(key, "duel-rekey") == 0)  gdsf->rekey_on = atoi(value) != 0;
    else if (strcasecmp(key, "duel-warm") == 0)   gdsf->warm_on = atoi(value) != 0;
    else if (strcasecmp(key, "duel-seed") == 0)   gdsf->duel_seed = strtoull(value, nullptr, 10);
    else if (strcasecmp(key, "shadow") == 0)      gdsf->is_shadow = (atoi(value) != 0);
    else ERROR("GDSF_GCA3 does not have parameter %s\n", key);
    }
  free(to_free);

  // 범위 검사는 모든 키를 다 읽은 뒤에
  if (gdsf->learn) {
    if (gdsf->rho_min <= 0 || gdsf->rho_min > gdsf->rho_max)
      ERROR("GDSF_GCA3: need 0 < rho-min <= rho-max\n");
    if (gdsf->rho < gdsf->rho_min || gdsf->rho > gdsf->rho_max)
      ERROR("GDSF_GCA3: with learn=1, rho must be in [rho-min, rho-max]\n");
  } else if (gdsf->rho < 0) {
    ERROR("GDSF_GCA3: rho must be >= 0\n");
  }
  if (gdsf->eta < 0 || gdsf->w_mem <= 0 || gdsf->w_burst <= 0 || gdsf->ghost_ratio < 0)
    ERROR("GDSF_GCA3: invalid eta / w-mem / w-burst / ghost-ratio\n");
  if (gdsf->w_res <= 0)
    ERROR("GDSF_GCA3: w-res must be > 0\n");
  if (gdsf->gamma < 0)
    ERROR("GDSF_GCA3: gamma must be >= 0\n");
  if (gdsf->lat_alpha < 0 || gdsf->lat_beta < 0 || gdsf->lat_alpha + gdsf->lat_beta <= 0)
    ERROR("GDSF_GCA3: need lat-alpha >= 0, lat-beta >= 0, not both 0\n");
  if (gdsf->freq_exp < 0) ERROR("GDSF_GCA3: freq-exp must be >= 0\n");
  if (gdsf->duel_sample <= 0 || gdsf->duel_sample > 1) ERROR("GDSF_GCA3: duel-sample must be in (0, 1]\n");
  if (gdsf->duel_window <= 0) ERROR("GDSF_GCA3: duel-window must be > 0\n");
  if (gdsf->shadow_min < 0) ERROR("GDSF_GCA3: shadow-min must be >= 0\n");
  if (gdsf->duel_smooth < 0 || gdsf->duel_smooth >= 1) ERROR("GDSF_GCA3: duel-smooth must be in [0, 1)\n");
}
/////////////////////////////////////////////////

//////////////////////////////
//ghost erase / insert
//////////////////////////////
static void ghost_erase(eviction::GDSF_GCA3 *g, decltype(g->ghost_map)::iterator it){
  g->ghost_bytes -= it->second.first.obj_size;
  g->ghost_lru.erase(it->second.second);
  g->ghost_map.erase(it);
}

static void ghost_insert(eviction::GDSF_GCA3 *g, obj_id_t id, const eviction::ghost_entry3 &e){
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
static inline double gca_value(const eviction::GDSF_GCA3 *g, double freq, int64_t size){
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
static void gca_episode_clock(eviction::GDSF_GCA3 *gdsf) {
  if (gdsf->n_evicted_in_epi <= 0) return;
  double rho = gdsf->fixed_rho >= 0 ? gdsf->fixed_rho
               : gdsf->learn ? exp(gdsf->log_rho) : gdsf->rho;
  double delta = std::max(0.0, gdsf->max_evicted_key - gdsf->clock_base); //delta는 항상 0이상 -> clock이 항상 증가
  gdsf->clock = gdsf->clock_base + rho * delta;
}

//////////////////////////////////////////////////
//set-dueling
//////////////////////////////////////////////////
//objects in the duel sample: a fixed hash of the id (splitmix64), so the same objects every time
static inline bool gca3_sampled(const eviction::GDSF_GCA3 *g, obj_id_t id) {
  uint64_t z = (uint64_t)id + 0x9e3779b97f4a7c15ULL + g->duel_seed * 0xd1b54a32d192ed03ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  z ^= z >> 31;
  return (double)(z % 1000000) < g->duel_sample * 1e6;
}

//shadow k's clock at main request t (linear between the sampled points)
static double gca3_shadow_clock_at(const eviction::GDSF_GCA3 *g, size_t k, int64_t t) {
  const auto &h = g->clock_hist[k];
  if (h.empty()) return 0.0;
  auto it = std::upper_bound(h.begin(), h.end(), std::make_pair(t, 1e308));
  if (it == h.begin()) return h.front().second;
  if (it == h.end()) return h.back().second;
  auto a = *(it - 1), b = *it;
  return a.second + (b.second - a.second) * (double)(t - a.first) / (double)(b.first - a.first);
}

//switch to candidate k without rekey (first decision only): K' = K - V_old + V_new
static void gca3_set_freq_exp(eviction::GDSF_GCA3 *g, double e) {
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

//rekey (fix 4): rebuild the main queue with candidate k's clock history and value
static void gca3_rekey(eviction::GDSF_GCA3 *g, size_t k) {
  auto *sh = reinterpret_cast<eviction::GDSF_GCA3 *>(g->shadows[k]->eviction_params);
  g->freq_exp = g->cand_exp[k];
  std::set<eviction::pq_node_type> npq;
  for (const auto &n : g->pq) {
    eviction::pq_node_type m = n;
    m.priority = gca3_shadow_clock_at(g, k, n.last_request_vtime) +
                 gca_value(g, (double)n.obj->freq, n.obj->obj_size);
    npq.insert(m);
    g->pq_map[n.obj] = m;
  }
  g->pq.swap(npq);
  g->clock = sh->clock;
  g->clock_base = sh->clock;
  g->max_evicted_key = sh->clock;
  g->n_switch++;
}

//one main request: replay it in every shadow if sampled; every duel_window sampled requests, follow
//the candidate with the lowest smoothed shadow miss cost
static void gca3_duel_step(eviction::GDSF_GCA3 *g, const request_t *req) {
  if (!gca3_sampled(g, req->obj_id)) return;
  double c = g->latency_cost ? g->lat_alpha + g->lat_beta * ((double)req->obj_size / 1024 / 1024)
                             : (g->gamma == 0.0 ? (double)req->obj_size : 1.0);
  for (size_t k = 0; k < g->shadows.size(); k++) {
    cache_t *sh = g->shadows[k];
    if (!sh->get(sh, req)) { g->shadow_cost[k] += c; g->shadow_total[k] += c; }
  }
  g->sampled_total += c;
  if (++g->duel_n % g->duel_window == 0) {
    for (size_t k = 0; k < g->shadow_cost.size(); k++)
      g->shadow_score[k] = g->duel_smooth * g->shadow_score[k] + g->shadow_cost[k];
    std::fill(g->shadow_cost.begin(), g->shadow_cost.end(), 0.0);
    size_t best = 0;
    for (size_t k = 1; k < g->shadow_score.size(); k++)
      if (g->shadow_score[k] < g->shadow_score[best]) best = k;
    if ((int)best != g->cur_cand) {
      if (g->rekey_on && g->cur_cand >= 0) gca3_rekey(g, best);
      else if (g->cand_exp[best] != g->freq_exp) gca3_set_freq_exp(g, g->cand_exp[best]);
      else if (g->cur_cand >= 0) g->n_switch++;
      g->fixed_rho = g->cand_rho[best];
      if (g->fixed_rho < 0 && g->adopt_rho) {  //learned-rho candidate: adopt the shadow's recent average rho (fix 3)
        auto *sh = reinterpret_cast<eviction::GDSF_GCA3 *>(g->shadows[best]->eviction_params);
        g->log_rho = sh->log_rho_avg;
      }
      g->resurrect = g->cand_res[best] >= 0 ? g->cand_res[best] != 0 : g->own_resurrect;
      g->cur_cand = (int)best;
    }
  }
}

//build one shadow per candidate (size = duel-sample x cache size)
static void gca3_make_shadows(eviction::GDSF_GCA3 *gdsf) {
  common_cache_params_t sp = gdsf->shadow_cparams;
  sp.cache_size = std::max<int64_t>(1, (int64_t)(gdsf->shadow_cparams.cache_size * gdsf->duel_sample));
  for (size_t k = 0; k < gdsf->cand_exp.size(); k++) {
    char buf[128];
    if (gdsf->cand_rho[k] < 0)
      snprintf(buf, sizeof(buf), "freq-exp=%.17g,shadow=1", gdsf->cand_exp[k]);
    else
      snprintf(buf, sizeof(buf), "freq-exp=%.17g,shadow=1,learn=0,rho=%.17g",
               gdsf->cand_exp[k], gdsf->cand_rho[k]);
    std::string sp_str = gdsf->shadow_base + buf;
    if (gdsf->cand_res[k] >= 0) sp_str += gdsf->cand_res[k] ? ",resurrect=1" : ",resurrect=0";
    gdsf->shadows.push_back(GDSF_GCA3_init(sp, sp_str.c_str()));
  }
}

//warm start (fix 6): fill the new shadows with the main cache's sampled objects. Called once, right
//after gca3_make_shadows() at the main cache's first fill, before its first eviction. The main cache
//then holds every object requested so far, its clock is 0, its ghost is empty and rho has not been
//learned, so that state does not depend on the candidate. If the copy exceeds the shadow size (byte
//sampling error), one eviction episode follows.
static void gca3_warm_shadows(eviction::GDSF_GCA3 *g, cache_t *cache, const request_t *req) {
  if (g->clock != 0.0 || g->n_evicted_in_epi != 0 || !g->ghost_map.empty())
    ERROR("GDSF_GCA3: the shadows must be built before the first eviction\n");
  //copy in last-access order, so that ties of K keep the FIFO order of the main cache
  std::vector<eviction::pq_node_type> nodes;
  for (const auto &n : g->pq)
    if (gca3_sampled(g, n.obj->obj_id)) nodes.push_back(n);
  std::sort(nodes.begin(), nodes.end(), [](const eviction::pq_node_type &a,
                                          const eviction::pq_node_type &b) {
    return a.last_request_vtime < b.last_request_vtime;
  });
  g->warm_objs = (int64_t)nodes.size();
  for (cache_t *shc : g->shadows) {
    auto *sh = reinterpret_cast<eviction::GDSF_GCA3 *>(shc->eviction_params);
    for (const auto &n : nodes) {
      request_t r = *req;
      r.obj_id = n.obj->obj_id;
      r.obj_size = n.obj->obj_size;
      cache_obj_t *obj = cache_insert_base(shc, &r);
      obj->freq = n.obj->freq;
      if (sh->pin_mode) {
        auto it = g->pin_count.find(n.obj->obj_id);
        if (it != g->pin_count.end()) sh->pin_count[obj->obj_id] = it->second;
      }
      sh->bytes_admitted += obj->obj_size;
      //clock is 0 before the first eviction: K = V with this shadow's beta_f
      eviction::pq_node_type node = {obj, sh->clock + gca_value(sh, (double)obj->freq, obj->obj_size),
                                     n.last_request_vtime};
      sh->pq.insert(node);
      sh->pq_map[obj] = node;
    }
    //vtimes are the main cache's request numbers: continue from there so new objects come after
    shc->n_req = cache->n_req;
    sh->clock_base = sh->clock;
    sh->n_evicted_in_epi = 0;
    sh->evict_blocked = false;
    int64_t before = shc->n_obj;
    while (shc->get_occupied_byte(shc) > shc->cache_size && shc->n_obj > 0) {
      shc->evict(shc, req);
      if (sh->evict_blocked) break;
    }
    gca_episode_clock(sh);
    g->warm_evicted = std::max<int64_t>(g->warm_evicted, before - shc->n_obj);
  }
}
//////////////////////////////////////////////////

/**
 * @brief initialize the cache
 *
 * @param ccache_params some common cache parameters
 * @param params cache specific parameters, see parse_params
 */
cache_t *GDSF_GCA3_init(const common_cache_params_t ccache_params,
                   const char *params) {
  cache_t *cache = cache_struct_init("GDSF_GCA3", ccache_params, params);
  cache->eviction_params = reinterpret_cast<void *>(new eviction::GDSF_GCA3);
  GDSF_GCA3_parse_params(cache, params);

  auto *gdsf = reinterpret_cast<eviction::GDSF_GCA3 *>(cache->eviction_params);

  gdsf->log_rho = log(gdsf->rho);
  gdsf->log_rho_avg = gdsf->log_rho;
  gdsf->ghost_capacity = (int64_t)(ccache_params.cache_size * gdsf->ghost_ratio);
  gdsf->own_resurrect = gdsf->resurrect;
  if (!gdsf->duel_cands.empty()) {
    if (strcasecmp(gdsf->duel_cands.c_str(), "off") == 0) {
      gdsf->duel = false;
    } else {
      gdsf->cand_exp.clear(); gdsf->cand_rho.clear(); gdsf->cand_res.clear();
      char *v = strdup(gdsf->duel_cands.c_str()), *rest = v, *tok;
      while ((tok = strsep(&rest, "/")) != nullptr) {
        if (tok[0] == '\0') continue;
        char *e = strsep(&tok, ":"), *r = strsep(&tok, ":"), *z = strsep(&tok, ":");
        if (e == nullptr || r == nullptr || z == nullptr) ERROR("GDSF_GCA3: duel-cands entries are e:r:s\n");
        gdsf->cand_exp.push_back(strtod(e, nullptr));
        gdsf->cand_rho.push_back(strcasecmp(r, "L") == 0 ? -1.0 : strtod(r, nullptr));
        gdsf->cand_res.push_back(strcmp(z, "-") == 0 ? -1 : atoi(z) != 0);
      }
      free(v);
      if (gdsf->cand_exp.size() < 2) ERROR("GDSF_GCA3: duel-cands needs at least 2 candidates\n");
    }
  }
  if (gdsf->is_shadow) gdsf->duel = false;
  if (gdsf->duel) {
    //shadow parameters: this cache's own, minus dueling (the shadows get their candidate's)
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
    gdsf->shadow_base = base;
    gdsf->shadow_cparams = ccache_params;
    gdsf->shadow_cost.assign(gdsf->cand_exp.size(), 0.0);
    gdsf->shadow_score.assign(gdsf->cand_exp.size(), 0.0);
    gdsf->shadow_total.assign(gdsf->cand_exp.size(), 0.0);
    gdsf->clock_hist.assign(gdsf->cand_exp.size(), {{0, 0.0}});
    gdsf->exp_reqs.assign(gdsf->cand_exp.size(), 0);
    //the shadows are built at the main cache's first fill (GDSF_GCA3_get)
  }

  cache->cache_init = GDSF_GCA3_init;
  cache->cache_free = GDSF_GCA3_free;
  cache->get = GDSF_GCA3_get;
  cache->find = GDSF_GCA3_find;
  cache->insert = GDSF_GCA3_insert;
  cache->evict = GDSF_GCA3_evict;
  cache->to_evict = GDSF_GCA3_to_evict;
  cache->remove = GDSF_GCA3_remove;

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
static void GDSF_GCA3_free(cache_t *cache) {
  auto *gdsf = reinterpret_cast<eviction::GDSF_GCA3 *>(cache->eviction_params);
  if (gdsf->duel) {
    int64_t tot = 0;
    for (auto n : gdsf->exp_reqs) tot += n;
    fprintf(stderr, "GDSF_GCA3 duel: freq-exp candidates");
    for (size_t k = 0; k < gdsf->cand_exp.size(); k++) {
      fprintf(stderr, " %g:%s:%s", gdsf->cand_exp[k],
              gdsf->cand_rho[k] < 0 ? "L" : std::to_string(gdsf->cand_rho[k]).substr(0, 4).c_str(),
              gdsf->cand_res[k] < 0 ? "-" : gdsf->cand_res[k] ? "1" : "0");
      fprintf(stderr, ":%.1f%%", tot ? 100.0 * gdsf->exp_reqs[k] / tot : 0.0);
    }
    fprintf(stderr, " (share of requests), switches %lld, final freq-exp %g\n",
            (long long)gdsf->n_switch, gdsf->freq_exp);
    fprintf(stderr, "GDSF_GCA3 duel-sample %.3f, shadow miss cost ratio:", gdsf->duel_sample);
    for (size_t k = 0; k < gdsf->cand_exp.size(); k++)
      fprintf(stderr, " %.4f", gdsf->sampled_total > 0 ? gdsf->shadow_total[k] / gdsf->sampled_total : 0.0);
    fprintf(stderr, ", warm copy %lld objs (%lld evicted after it), raw shadow cost", (long long)gdsf->warm_objs,
            (long long)gdsf->warm_evicted);
    for (size_t k = 0; k < gdsf->cand_exp.size(); k++) fprintf(stderr, " %.0f", gdsf->shadow_total[k]);
    fprintf(stderr, " / sampled %.0f\n", gdsf->sampled_total);
    for (cache_t *sh : gdsf->shadows) sh->cache_free(sh);
  }
  delete gdsf;
  cache_struct_free(cache);
}

/**
 * @brief user facing API: one request
 * @return true if cache hit, false if cache miss
 */
static bool GDSF_GCA3_get(cache_t *cache, const request_t *req) {
  auto *gdsf = reinterpret_cast<eviction::GDSF_GCA3 *>(cache->eviction_params);
  //first fill: build the shadows (fixes 1 and 6)
  if (gdsf->duel && gdsf->shadows.empty() &&
      cache->get_occupied_byte(cache) + req->obj_size > cache->cache_size && cache->n_obj > 0) {
    gdsf->duel_sample = std::clamp((double)gdsf->shadow_min / (double)cache->n_obj, gdsf->duel_sample, 1.0);
    gca3_make_shadows(gdsf);
    if (gdsf->warm_on) gca3_warm_shadows(gdsf, cache, req);
  }
  if (gdsf->duel && !gdsf->shadows.empty()) {
    gca3_duel_step(gdsf, req);
    if (gdsf->cur_cand >= 0) gdsf->exp_reqs[gdsf->cur_cand]++;
    else
      for (size_t k = 0; k < gdsf->cand_exp.size(); k++)  //before the first decision: freq-exp, own rho
        if (gdsf->cand_exp[k] == gdsf->freq_exp && (gdsf->cand_rho[k] < 0) == gdsf->learn) { gdsf->exp_reqs[k]++; break; }
  }
  cache_obj_t *obj = cache->find(cache, req, true);
  bool hit = (obj != NULL);
  if (gdsf->duel && cache->n_req % gdsf->hist_every == 0)
    for (size_t k = 0; k < gdsf->shadows.size(); k++)
      gdsf->clock_hist[k].emplace_back(cache->n_req,
          reinterpret_cast<eviction::GDSF_GCA3 *>(gdsf->shadows[k]->eviction_params)->clock);

  //cache miss
  if (!hit && cache->can_insert(cache, req)) {
    //ghost look up
    auto it = gdsf->ghost_map.find(req->obj_id);
    //ghost에서 발견됨 -> rho 업데이트
    if (it != gdsf->ghost_map.end()){
      const eviction::ghost_entry3 &e = it->second.first;
      double turns = (double)(gdsf->bytes_admitted - e.bytes_admitted_at_evict)/ cache->cache_size;
      //고정 rho 후보를 따르는 동안에는 학습하지 않는다 (fix 3; duel-adopt-rho=0이면 계속 학습)
      if (gdsf->learn && (gdsf->fixed_rho < 0 || !gdsf->adopt_rho)){
        double s = std::min(1.0, std::max(0.0, e.slack_norm));
        double g = 2.0 * s -1.0; //s가 0이면 -1(aging 늦추기), s가 1이면 1(aging 강하게)
        double w = exp(-turns / gdsf->w_mem); //금방 재요청된건지 아닌지 표현
        if (g > 0) g *= exp(-turns / gdsf->w_burst); //g>0일때 한참 뒤에 재요청된 item의 영향 작게
        gdsf->log_rho += gdsf->eta *w *g;
        gdsf->log_rho = std::clamp(gdsf->log_rho, log(gdsf->rho_min), log(gdsf->rho_max));
        gdsf->log_rho_avg += (gdsf->log_rho - gdsf->log_rho_avg) / gdsf->adopt_avg_n;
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

static cache_obj_t *GDSF_GCA3_find(cache_t *cache, const request_t *req,
                              bool update_cache) {
  cache->n_req += 1;

  auto *gdsf = reinterpret_cast<eviction::GDSF_GCA3 *>(cache->eviction_params);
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
static cache_obj_t *GDSF_GCA3_insert(cache_t *cache, const request_t *req) {
  auto *gdsf = reinterpret_cast<eviction::GDSF_GCA3 *>(cache->eviction_params);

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

static cache_obj_t *GDSF_GCA3_to_evict(cache_t *cache, const request_t *req) {
  auto *gdsf = reinterpret_cast<eviction::GDSF_GCA3 *>(cache->eviction_params);
  eviction::pq_node_type p = gdsf->peek_lowest_score(); //victim 선택
  return p.obj;
}

static void GDSF_GCA3_evict(cache_t *cache, const request_t *req) {
  auto *gdsf = reinterpret_cast<eviction::GDSF_GCA3 *>(cache->eviction_params);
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

static bool GDSF_GCA3_remove(cache_t *cache, obj_id_t obj_id) {
  auto *gdsf = reinterpret_cast<eviction::GDSF_GCA3 *>(cache->eviction_params);
  return gdsf->remove(cache, obj_id);
}

/**
 * @brief pin=1에서 외부 driver(bin/pinsim)가 trace의 unpin 사건마다 부른다.
 * object의 pin 수를 1 줄이고, 0이 되면 다시 축출 후보가 된다.
 * pin되지 않은 object를 unpin하면 trace나 driver가 잘못된 것이므로 멈춘다.
 */
void GDSF_GCA3_unpin(cache_t *cache, obj_id_t obj_id) {
  auto *gdsf = reinterpret_cast<eviction::GDSF_GCA3 *>(cache->eviction_params);
  if (gdsf->duel && gca3_sampled(gdsf, obj_id))
    for (cache_t *sh : gdsf->shadows) GDSF_GCA3_unpin(sh, obj_id);
  auto it = gdsf->pin_count.find(obj_id);
  if (!gdsf->pin_mode || it == gdsf->pin_count.end()) {
    //a shadow is smaller than the main cache, so it may not have admitted the object at all
    if (gdsf->is_shadow) return;
    ERROR("GDSF_GCA3: unpin of object %llu that is not pinned\n", (unsigned long long)obj_id);
  }
  if (--it->second == 0) gdsf->pin_count.erase(it);
}

/** @brief 남은 object가 모두 pin되어 용량을 넘긴 채 삽입한 횟수 (pin=1) */
int64_t GDSF_GCA3_n_evict_blocked(const cache_t *cache) {
  return reinterpret_cast<const eviction::GDSF_GCA3 *>(cache->eviction_params)->n_evict_blocked;
}


#ifdef __cplusplus
}
#endif
