/* LRU-SP (port of the mentor's lara_sim libCacheSim LRUSP.c, without the pin API)
 *
 * Objects are grouped by category = max(0, floor(log2(size / freq))), one LRU queue per category.
 * Eviction looks at the tail of every queue and evicts the one with the largest
 * (n_req - last_access) * size / freq.
 * Per-object state uses the CR_LFU metadata slot (freq, last_access_vtime).
 * Difference from the original: evict removes the object from its queue once and then calls
 * cache_evict_base (the original called remove, which already frees the object, and then
 * cache_evict_base on it); the eviction order is the same.
 */
#include <assert.h>
#include <glib.h>
#include <math.h>

#include "../../dataStructure/hashtable/hashtable.h"
#include "../../include/libCacheSim/evictionAlgo.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
  cache_obj_t *q_head;
  cache_obj_t *q_tail;
} lrusp_queue_t;

typedef struct {
  GHashTable *freq_map;  // category -> LRU queue
  int64_t min_category;
  int64_t max_category;
} LRU_SP_params_t;

static void LRU_SP_free(cache_t *cache);
static bool LRU_SP_get(cache_t *cache, const request_t *req);
static cache_obj_t *LRU_SP_find(cache_t *cache, const request_t *req, const bool update_cache);
static cache_obj_t *LRU_SP_insert(cache_t *cache, const request_t *req);
static cache_obj_t *LRU_SP_to_evict(cache_t *cache, const request_t *req);
static void LRU_SP_evict(cache_t *cache, const request_t *req);
static bool LRU_SP_remove(cache_t *cache, const obj_id_t obj_id);

static void free_lrusp_queue(gpointer data) { my_free(sizeof(lrusp_queue_t), data); }

static int64_t lrusp_category(cache_obj_t *obj) {
  int64_t c = (int64_t)log2((double)obj->obj_size / (double)obj->CR_LFU.freq);
  return c < 0 ? 0 : c;
}

static lrusp_queue_t *lrusp_queue(LRU_SP_params_t *params, int64_t category, bool create) {
  lrusp_queue_t *q = g_hash_table_lookup(params->freq_map, GSIZE_TO_POINTER(category));
  if (q == NULL && create) {
    q = my_malloc_n(lrusp_queue_t, 1);
    q->q_head = q->q_tail = NULL;
    g_hash_table_insert(params->freq_map, GSIZE_TO_POINTER(category), q);
    if (category < params->min_category) params->min_category = category;
    if (category > params->max_category) params->max_category = category;
  }
  return q;
}

cache_t *LRU_SP_init(const common_cache_params_t ccache_params, const char *cache_specific_params) {
  cache_t *cache = cache_struct_init("LRU-SP", ccache_params, cache_specific_params);
  cache->cache_init = LRU_SP_init;
  cache->cache_free = LRU_SP_free;
  cache->get = LRU_SP_get;
  cache->find = LRU_SP_find;
  cache->insert = LRU_SP_insert;
  cache->evict = LRU_SP_evict;
  cache->remove = LRU_SP_remove;
  cache->to_evict = LRU_SP_to_evict;
  cache->obj_md_size = ccache_params.consider_obj_metadata ? 8 * 2 + 1 : 0;

  LRU_SP_params_t *params = my_malloc_n(LRU_SP_params_t, 1);
  cache->eviction_params = params;
  params->freq_map = g_hash_table_new_full(g_direct_hash, g_direct_equal, NULL, free_lrusp_queue);
  params->min_category = INT64_MAX;
  params->max_category = INT64_MIN;
  return cache;
}

static void LRU_SP_free(cache_t *cache) {
  LRU_SP_params_t *params = (LRU_SP_params_t *)cache->eviction_params;
  g_hash_table_destroy(params->freq_map);
  my_free(sizeof(LRU_SP_params_t), params);
  cache_struct_free(cache);
}

static bool LRU_SP_get(cache_t *cache, const request_t *req) { return cache_get_base(cache, req); }

static cache_obj_t *LRU_SP_find(cache_t *cache, const request_t *req, const bool update_cache) {
  cache_obj_t *obj = cache_find_base(cache, req, update_cache);
  if (obj == NULL || !update_cache) return obj;
  LRU_SP_params_t *params = (LRU_SP_params_t *)cache->eviction_params;
  int64_t old_c = lrusp_category(obj);
  obj->CR_LFU.freq++;
  obj->CR_LFU.last_access_vtime = cache->n_req;
  int64_t new_c = lrusp_category(obj);
  // as in the original: an object moves (to the head of its new queue) only when its category
  // changes; a hit that keeps the category does not move it
  if (old_c == new_c) return obj;
  lrusp_queue_t *oq = lrusp_queue(params, old_c, false);
  assert(oq != NULL);
  remove_obj_from_list(&oq->q_head, &oq->q_tail, obj);
  lrusp_queue_t *nq = lrusp_queue(params, new_c, true);
  prepend_obj_to_head(&nq->q_head, &nq->q_tail, obj);
  return obj;
}

static cache_obj_t *LRU_SP_insert(cache_t *cache, const request_t *req) {
  cache_obj_t *obj = cache_insert_base(cache, req);
  obj->CR_LFU.freq = 1;
  obj->CR_LFU.last_access_vtime = cache->n_req;
  lrusp_queue_t *q = lrusp_queue((LRU_SP_params_t *)cache->eviction_params, lrusp_category(obj), true);
  prepend_obj_to_head(&q->q_head, &q->q_tail, obj);
  return obj;
}

static cache_obj_t *LRU_SP_to_evict(cache_t *cache, const request_t *req) {
  LRU_SP_params_t *params = (LRU_SP_params_t *)cache->eviction_params;
  cache_obj_t *best = NULL;
  double best_v = -1;
  for (int64_t c = params->min_category; c <= params->max_category; c++) {
    lrusp_queue_t *q = lrusp_queue(params, c, false);
    if (q == NULL || q->q_tail == NULL) continue;
    cache_obj_t *obj = q->q_tail;
    double v = (double)(cache->n_req - obj->CR_LFU.last_access_vtime) * obj->obj_size / obj->CR_LFU.freq;
    if (v > best_v) { best_v = v; best = obj; }
  }
  return best;
}

static void LRU_SP_evict(cache_t *cache, const request_t *req) {
  cache_obj_t *obj = LRU_SP_to_evict(cache, req);
  if (obj == NULL) { ERROR("LRU-SP: no object to evict\n"); abort(); }
  lrusp_queue_t *q = lrusp_queue((LRU_SP_params_t *)cache->eviction_params, lrusp_category(obj), false);
  remove_obj_from_list(&q->q_head, &q->q_tail, obj);
  cache_evict_base(cache, obj, true);
}

static bool LRU_SP_remove(cache_t *cache, const obj_id_t obj_id) {
  cache_obj_t *obj = hashtable_find_obj_id(cache->hashtable, obj_id);
  if (obj == NULL) return false;
  lrusp_queue_t *q = lrusp_queue((LRU_SP_params_t *)cache->eviction_params, lrusp_category(obj), false);
  if (q != NULL) remove_obj_from_list(&q->q_head, &q->q_tail, obj);
  cache_remove_obj_base(cache, obj, true);
  return true;
}

#ifdef __cplusplus
}
#endif
