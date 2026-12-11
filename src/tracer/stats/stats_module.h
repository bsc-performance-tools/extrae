#pragma once

#include "common.h"
#include "stats_types.h"
#include "OMP/omp_stats.h"

#if defined(MPI_SUPPORT)
# include "MPI/mpi_stats.h"
#else
# define MPI_BURST_STATS_COUNT 0
#endif

#define STATS_SIZE_PER_GROUP MAX((int)MPI_BURST_STATS_COUNT, (int)OMP_BURST_STATS_COUNT)


/**
 * These are the routines that every runtime statistic has to implement.
 *
 * They only operate on the objects they receive. The accumulator of each thread
 * is kept by this module (see xtr_stats_get_thread_accumulator), so the runtimes
 * do not keep any per-thread data of their own.
*/
typedef struct stats_vtable
{
  xtr_runtime_stats_t * (*new) (void);
  void (*reset) (xtr_runtime_stats_t *self);
  void (*copyto) (xtr_runtime_stats_t *self, xtr_runtime_stats_t *dest);
  void (*subtract) (xtr_runtime_stats_t *self, xtr_runtime_stats_t *subtrahend, xtr_runtime_stats_t *destination);
  unsigned int (*get_positive_values_and_ids) (xtr_runtime_stats_t *self, INT32 *out_type, UINT64 *out_values);
  stats_info_t * (*get_ids_and_descriptions) ( void );
  void (*free) (xtr_runtime_stats_t *self);
  unsigned int nevents;
}stats_vtable_st;


/**
 * @brief Initializes the statistics of every enabled runtime.
 */
void xtr_stats_initialize (void);

/**
 * @brief Returns the accumulator where the runtimes add the activity of thread tid, creating it on first use.
 * @param tid Thread whose accumulator is requested.
 * @return The accumulator, or NULL if the module is not initialized or tid has no thread data.
 * @note To read the statistics, take a snapshot with xtr_stats_dup_current_stats instead.
 */
xtr_stats_t *xtr_stats_get_thread_accumulator (unsigned tid);

/**
 * @brief Sets every statistic in stats_obj to zero.
 * @param stats_obj Statistics object to reset.
 */
void xtr_stats_reset (xtr_stats_t *stats_obj);

/**
 * @brief Creates a snapshot of the calling thread's accumulator.
 * @return New statistics object, to be released with xtr_stats_free().
 */
xtr_stats_t *xtr_stats_dup_current_stats (void);

/**
 * @brief Copies the statistics of stats_obj_from into stats_obj_to.
 * @param stats_obj_from Source statistics object.
 * @param stats_obj_to Destination statistics object.
 */
void xtr_stats_copyto (xtr_stats_t *stats_obj_from, xtr_stats_t *stats_obj_to);

/**
 * @brief Copies the calling thread's accumulator into stats_obj_to.
 * @param stats_obj_to Destination statistics object.
 */
void xtr_stats_copy_current_stats (xtr_stats_t *stats_obj_to);

/**
 * @brief Retrieves the positive statistics of stats_obj and their ids, per runtime.
 * @param stats_obj Statistics object to read.
 * @param out_num Number of values written for each runtime.
 * @param out_ids Statistic ids, per runtime.
 * @param out_values Statistic values, per runtime.
 */
void xtr_stats_get_values (xtr_stats_t *stats_obj, int out_num[], INT32 out_ids[][STATS_SIZE_PER_GROUP], UINT64 out_values[][STATS_SIZE_PER_GROUP]);

/**
 * @brief Selects which statistics of a runtime group are emitted into the trace.
 * @param metrics_to_report Names of the statistics to emit.
 * @param num_metrics Number of names, or ENABLE_ALL_METRICS to emit them all.
 * @param group Runtime group the names refer to.
 * @return Number of selected statistics, or -1 if the group is not available.
 */
int xtr_stats_set_metrics_to_report(char **metrics_to_report, int num_metrics, enum stats_group group);

/**
 * @brief Returns the ids and descriptions of every runtime, indexed by 'enum stats_group'.
 * @return Description table; disabled runtimes have a NULL entry.
 */
stats_info_t **xtr_stats_get_description_table(void);

/**
 * @brief Stores minuend - subtrahend into destination.
 * @param minuend Statistics object to subtract from.
 * @param subtrahend Statistics object to subtract.
 * @param destination Statistics object where the result is stored.
 */
void xtr_stats_subtract (xtr_stats_t *minuend, xtr_stats_t *subtrahend, xtr_stats_t *destination);

/**
 * @brief Releases a statistics object created by this module.
 * @param stats Statistics object to release.
 */
void xtr_stats_free (xtr_stats_t *stats);

/**
 * @brief Releases the accumulator of every thread.
 * @note Call it only when no thread updates the statistics anymore.
 */
void xtr_stats_finalize (void);

/**
 * @brief Prints the MPI and OpenMP statistics of stats_obj for debugging.
 * @param stats_obj Statistics object to print.
 */
void xtr_print_debug_stats (xtr_stats_t *stats_obj);
