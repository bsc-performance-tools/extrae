/*****************************************************************************\
 *                        ANALYSIS PERFORMANCE TOOLS                         *
 *                                   Extrae                                  *
 *              Instrumentation package for parallel applications            *
 *****************************************************************************
 *     ___     This library is free software; you can redistribute it and/or *
 *    /  __         modify it under the terms of the GNU LGPL as published   *
 *   /  /  _____    by the Free Software Foundation; either version 2.1      *
 *  /  /  /     \   of the License, or (at your option) any later version.   *
 * (  (  ( B S C )                                                           *
 *  \  \  \_____/   This library is distributed in hope that it will be      *
 *   \  \__         useful but WITHOUT ANY WARRANTY; without even the        *
 *    \___          implied warranty of MERCHANTABILITY or FITNESS FOR A     *
 *                  PARTICULAR PURPOSE. See the GNU LGPL for more details.   *
 *                                                                           *
 * You should have received a copy of the GNU Lesser General Public License  *
 * along with this library; if not, write to the Free Software Foundation,   *
 * Inc., 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA          *
 * The GNU LEsser General Public License is contained in the file COPYING.   *
 *                                 ---------                                 *
 *   Barcelona Supercomputing Center - Centro Nacional de Supercomputacion   *
\*****************************************************************************/

#include <mpi.h>
#include <stdlib.h>
#include <string.h>

#include "mpi_stats.h"
#include "stats_module.h"
#include "change_mode.h"
#include "taskid.h"
#include "threadid.h"
#include "stdio.h"
#include "common.h"
#include "xalloc.h"
#include "wrapper.h"

// # define DEBUG

#if defined(DEBUG)
#define DEBUG_MSG(format, args...) \
	{ if(TASKID == 0) fprintf (stderr, PACKAGE_NAME " [DEBUG] : " format " \n", ## args); }
#else
#define DEBUG_MSG(format, args...)
#endif




/**
 * Description table for MPI statistics, indexed by statistic id.
 * 'name' is the identifier accepted in <mpi><runtime-statistics> and
 * 'report_enabled' defaults to TRUE so that every statistic is emitted unless
 * the XML selects a subset (see 'xtr_stats_set_metrics_to_report').
 */
static stats_info_t MPI_stats_info[] = {
	[MPI_BURST_STATS_P2P_COUNT] = { MPI_BURST_STATS_P2P_COUNT, "P2P_COUNT", "Number of P2P MPI calls", TRUE },
	[MPI_BURST_STATS_P2P_BYTES_SENT] = { MPI_BURST_STATS_P2P_BYTES_SENT, "P2P_BYTES_SENT", "Bytes sent in P2P MPI calls", TRUE },
	[MPI_BURST_STATS_P2P_BYTES_RECV] = { MPI_BURST_STATS_P2P_BYTES_RECV, "P2P_BYTES_RECV", "Bytes received in P2P MPI calls", TRUE },
	[MPI_BURST_STATS_P2P_INCOMING_COUNT] = { MPI_BURST_STATS_P2P_INCOMING_COUNT, "P2P_INCOMING_COUNT", "Number of incoming P2P MPI calls", TRUE },
	[MPI_BURST_STATS_P2P_OUTGOING_COUNT] = { MPI_BURST_STATS_P2P_OUTGOING_COUNT, "P2P_OUTGOING_COUNT", "Number of outgoing P2P MPI calls", TRUE },
	[MPI_BURST_STATS_P2P_INCOMING_PARTNERS_COUNT] = { MPI_BURST_STATS_P2P_INCOMING_PARTNERS_COUNT, "P2P_INCOMING_PARTNERS_COUNT", "Number of partners in incoming communications", TRUE },
	[MPI_BURST_STATS_P2P_OUTGOING_PARTNERS_COUNT] = { MPI_BURST_STATS_P2P_OUTGOING_PARTNERS_COUNT, "P2P_OUTGOING_PARTNERS_COUNT", "Number of partners in outgoing communications", TRUE },
	[MPI_BURST_STATS_COLLECTIVE_COUNT] = { MPI_BURST_STATS_COLLECTIVE_COUNT, "COLLECTIVE_COUNT", "Number of Collective MPI calls", TRUE },
	[MPI_BURST_STATS_COLLECTIVE_BYTES_SENT] = { MPI_BURST_STATS_COLLECTIVE_BYTES_SENT, "COLLECTIVE_BYTES_SENT", "Bytes sent in Collective MPI calls", TRUE },
	[MPI_BURST_STATS_COLLECTIVE_BYTES_RECV] = { MPI_BURST_STATS_COLLECTIVE_BYTES_RECV, "COLLECTIVE_BYTES_RECV", "Bytes received in Collective MPI calls", TRUE },
	[MPI_BURST_STATS_COLLECTIVE_WORLD_COUNT] = { MPI_BURST_STATS_COLLECTIVE_WORLD_COUNT, "COLLECTIVE_WORLD_COUNT", "Number of Collective World MPI calls", TRUE },
	[MPI_BURST_STATS_COLLECTIVE_WORLD_BYTES_SENT] = { MPI_BURST_STATS_COLLECTIVE_WORLD_BYTES_SENT, "COLLECTIVE_WORLD_BYTES_SENT", "Bytes sent in Collective World calls", TRUE },
	[MPI_BURST_STATS_COLLECTIVE_WORLD_BYTES_RECV] = { MPI_BURST_STATS_COLLECTIVE_WORLD_BYTES_RECV, "COLLECTIVE_WORLD_BYTES_RECV", "Bytes received in Collective World calls", TRUE },
	[MPI_BURST_STATS_OTHER_COUNT] = { MPI_BURST_STATS_OTHER_COUNT, "OTHER_COUNT", "Number of Other MPI calls", TRUE },
	[MPI_BURST_STATS_TIME_IN_MPI] = { MPI_BURST_STATS_TIME_IN_MPI, "TIME_IN_MPI", "Elapsed time in MPI", TRUE },
	[MPI_BURST_STATS_TIME_IN_P2P] = { MPI_BURST_STATS_TIME_IN_P2P, "TIME_IN_P2P", "Elapsed time in P2P MPI calls", TRUE },
	[MPI_BURST_STATS_TIME_IN_COLLECTIVE] = { MPI_BURST_STATS_TIME_IN_COLLECTIVE, "TIME_IN_COLLECTIVE", "Elapsed time in Collective MPI calls", TRUE },
	[MPI_BURST_STATS_TIME_IN_COLLECTIVE_WORLD] = { MPI_BURST_STATS_TIME_IN_COLLECTIVE_WORLD, "TIME_IN_COLLECTIVE_WORLD", "Elapsed time in Collective World calls", TRUE },
	[MPI_BURST_STATS_TIME_IN_OTHER] = { MPI_BURST_STATS_TIME_IN_OTHER, "TIME_IN_OTHER", "Elapsed time in Other MPI calls", TRUE },
	[MPI_BURST_STATS_COUNT] = { -1, NULL, NULL, FALSE }
};


/**
 * @brief Returns whether the statistic 'id' has been selected to be emitted.
 */
static inline int mpi_stats_is_reported(int id)
{
	return MPI_stats_info[id].report_enabled;
}

/**
 * Number of ranks in MPI_COMM_WORLD, read once in 'xtr_stats_MPI_init'.
 * Every MPI statistics object, accumulator or snapshot, sizes its partner vectors
 * with this value, so objects can always be copied and subtracted.
 */
static int mpi_stats_world_size = 0;

static unsigned int mpi_stats_get_num_partners(int *partners_vector);

/**
 * @brief Returns the MPI statistics of the calling thread's accumulator, creating it on first use.
 *
 * Only the libraries built with burst mode contain the statistics module, so the
 * other libraries that compile this file never update MPI statistics.
 *
 * @return xtr_MPI_stats_t* The calling thread's MPI accumulator, or NULL if the statistics
 *         module is not initialized or MPI statistics are disabled.
 */
static xtr_MPI_stats_t *mpi_stats_get_accumulator(void)
{
#if defined(HAVE_BURST)
	xtr_stats_t *accumulator = xtr_stats_get_thread_accumulator(THREADID);

	return accumulator != NULL ? (xtr_MPI_stats_t *)accumulator->slots[MPI_STATS_GROUP] : NULL;
#else
	return NULL;
#endif
}

/**
 * @brief Initializes the MPI statistics module.
 * 
 * Reads the number of ranks in MPI_COMM_WORLD, which sizes the partner vectors
 * of every statistics object.
 */
void xtr_stats_MPI_init(void)
{
	mpi_stats_world_size = Extrae_get_num_tasks();
}

/**
 * @brief Allocates and initializes a new xtr_MPI_stats_t structure.
 * 
 * This function allocates memory for a new `xtr_MPI_stats_t` structure and initializes its fields,
 * including the `stats_mpi_thread_data_t` structure of a single thread and its associated P2P
 * partner arrays, sized with 'mpi_stats_world_size'. Sets all new memory to zero.
 * 
 * @return xtr_runtime_stats_t* A pointer to the newly allocated and initialized statistics object.
 */
xtr_runtime_stats_t *xtr_stats_MPI_new(void)
{
	xtr_MPI_stats_t *mpi_stats = xmalloc( sizeof(xtr_MPI_stats_t) );
	stats_mpi_thread_data_t *thread_data = NULL;

	mpi_stats->common_stats_field.category = MPI_STATS_GROUP;

	thread_data = xmalloc_and_zero(sizeof(stats_mpi_thread_data_t));
	thread_data->p2p_partner_in = xmalloc_and_zero(mpi_stats_world_size * sizeof(int));
	thread_data->p2p_partner_out = xmalloc_and_zero(mpi_stats_world_size * sizeof(int));
	mpi_stats->common_stats_field.data = thread_data;

	return (xtr_runtime_stats_t *)mpi_stats;
}

/**
 * @brief Resets the MPI statistics data of a statistics object.
 *
 * This function resets all the MPI statistics fields of the object to 0.
 * If `TRACING_MPI_STATISTICS` is enabled and the `origin_data` is not NULL, it clears all counters and timings.
 *
 * @param stats Pointer to the statistics object to reset.
 */
void xtr_stats_MPI_reset(xtr_runtime_stats_t *stats)
{
	int i;
	xtr_MPI_stats_t *mpi_stats = (xtr_MPI_stats_t *)stats;
	stats_mpi_thread_data_t *origin_data = mpi_stats->common_stats_field.data;

	if (TRACING_MPI_STATISTICS && origin_data != NULL)
	{
		origin_data->p2p_bytes_sent = 0;
		origin_data->p2p_bytes_recv = 0;
		origin_data->collective_bytes_sent = 0;
		origin_data->collective_bytes_recv = 0;
		origin_data->p2p_communications = 0;
		origin_data->collective_communications = 0;
		origin_data->collective_world_communications = 0;
		origin_data->collective_world_bytes_recv = 0;
		origin_data->collective_world_bytes_sent = 0;
		origin_data->others_count = 0;

		origin_data->p2p_communications_in = 0;
		origin_data->p2p_communications_out = 0;

		origin_data->begin_time[OTHER] = 0;
		origin_data->begin_time[P2P] = 0;
		origin_data->begin_time[COLLECTIVE] = 0;
		origin_data->begin_time[COLLECTIVE_COMM_WORLD] = 0;

		origin_data->elapsed_time[OTHER] = 0;
		origin_data->elapsed_time[P2P] = 0;
		origin_data->elapsed_time[COLLECTIVE] = 0;
		origin_data->elapsed_time[COLLECTIVE_COMM_WORLD] = 0;

		for (i = 0; i < mpi_stats_world_size; i++)
		{
			origin_data->p2p_partner_in[i] = 0;
			origin_data->p2p_partner_out[i] = 0;
		}
	}
}

/**
 * @brief Copies the MPI statistics data from one statistics object to another.
 *
 * @param stats_origin Pointer to the source statistics object.
 * @param stats_destination Pointer to the destination statistics object.
 */
void xtr_stats_MPI_copy(xtr_runtime_stats_t *stats_origin, xtr_runtime_stats_t *stats_destination)
{
  if (TRACING_MPI_STATISTICS)
  {
		stats_mpi_thread_data_t *origin_data = ((xtr_MPI_stats_t *)stats_origin)->common_stats_field.data;
		stats_mpi_thread_data_t *destination_data = ((xtr_MPI_stats_t *)stats_destination)->common_stats_field.data;

		if(origin_data != NULL && destination_data != NULL)
		{
			destination_data->p2p_bytes_sent = origin_data->p2p_bytes_sent;
			destination_data->p2p_bytes_recv = origin_data->p2p_bytes_recv;
			destination_data->collective_bytes_sent = origin_data->collective_bytes_sent;
			destination_data->collective_bytes_recv = origin_data->collective_bytes_recv;
			destination_data->p2p_communications = origin_data->p2p_communications;
			destination_data->collective_communications = origin_data->collective_communications;
			destination_data->collective_world_communications = origin_data->collective_world_communications;
			destination_data->collective_world_bytes_recv = origin_data->collective_world_bytes_recv;
			destination_data->collective_world_bytes_sent = origin_data->collective_world_bytes_sent;
			destination_data->others_count = origin_data->others_count;

			destination_data->p2p_communications_in = origin_data->p2p_communications_in;
			destination_data->p2p_communications_out = origin_data->p2p_communications_out;

			destination_data->begin_time[OTHER] = origin_data->begin_time[OTHER];
			destination_data->begin_time[P2P] = origin_data->begin_time[P2P];
			destination_data->begin_time[COLLECTIVE] = origin_data->begin_time[COLLECTIVE];
			destination_data->begin_time[COLLECTIVE_COMM_WORLD] = origin_data->begin_time[COLLECTIVE_COMM_WORLD];

			destination_data->elapsed_time[OTHER] = origin_data->elapsed_time[OTHER];
			destination_data->elapsed_time[P2P] = origin_data->elapsed_time[P2P];
			destination_data->elapsed_time[COLLECTIVE] = origin_data->elapsed_time[COLLECTIVE];
			destination_data->elapsed_time[COLLECTIVE_COMM_WORLD] = origin_data->elapsed_time[COLLECTIVE_COMM_WORLD];

			for(int i=0; i < mpi_stats_world_size; ++i)
			{
				destination_data->p2p_partner_in[i] = origin_data->p2p_partner_in[i];
				destination_data->p2p_partner_out[i] = origin_data->p2p_partner_out[i];
			}
		}
	}
}

/**
 * @brief Subtracts MPI statistics of one object from another and stores the result in a destination object.
 *
 * @param minuend Pointer to the statistics object containing the original statistics.
 * @param subtrahend Pointer to the statistics object containing the statistics to subtract.
 * @param destination Pointer to the statistics object where the result will be stored.
 *
 * @note Every field is read before it is written, so destination may be minuend or subtrahend.
 */
void xtr_stats_MPI_subtract(xtr_runtime_stats_t *minuend, xtr_runtime_stats_t *subtrahend, xtr_runtime_stats_t *destination)
{
	int i;
	unsigned int diff;

	if(TRACING_MPI_STATISTICS)
	{
		stats_mpi_thread_data_t *origin_data = ((xtr_MPI_stats_t *)minuend)->common_stats_field.data;
		stats_mpi_thread_data_t *subtrahend_data = ((xtr_MPI_stats_t *)subtrahend)->common_stats_field.data;
		stats_mpi_thread_data_t *destination_data = ((xtr_MPI_stats_t *)destination)->common_stats_field.data;

		if(origin_data != NULL && subtrahend_data != NULL && destination_data != NULL)
		{
			destination_data->p2p_bytes_sent = origin_data->p2p_bytes_sent - subtrahend_data->p2p_bytes_sent;
			destination_data->p2p_bytes_recv = origin_data->p2p_bytes_recv - subtrahend_data->p2p_bytes_recv;
			destination_data->collective_bytes_sent = origin_data->collective_bytes_sent - subtrahend_data->collective_bytes_sent;
			destination_data->collective_bytes_recv = origin_data->collective_bytes_recv - subtrahend_data->collective_bytes_recv;
			destination_data->p2p_communications = origin_data->p2p_communications - subtrahend_data->p2p_communications;
			destination_data->collective_communications = origin_data->collective_communications - subtrahend_data->collective_communications;
			destination_data->collective_world_communications = origin_data->collective_world_communications - subtrahend_data->collective_world_communications;
			destination_data->collective_world_bytes_recv = origin_data->collective_world_bytes_recv - subtrahend_data->collective_world_bytes_recv;
			destination_data->collective_world_bytes_sent = origin_data->collective_world_bytes_sent - subtrahend_data->collective_world_bytes_sent;
			destination_data->others_count = origin_data->others_count - subtrahend_data->others_count;

			destination_data->p2p_communications_in = origin_data->p2p_communications_in - subtrahend_data->p2p_communications_in;
			destination_data->p2p_communications_out = origin_data->p2p_communications_out - subtrahend_data->p2p_communications_out;

			for (i =0; i< NUM_MPI_CATEGORIES; ++i)
			{
				destination_data->elapsed_time[i] = origin_data->elapsed_time[i] - subtrahend_data->elapsed_time[i];
			}

			for (i = 0; i < mpi_stats_world_size; ++i)
			{
				diff = origin_data->p2p_partner_in[i] - subtrahend_data->p2p_partner_in[i];
				destination_data->p2p_partner_in[i] = diff > 0 ? diff : 0;
				diff = origin_data->p2p_partner_out[i] - subtrahend_data->p2p_partner_out[i];
				destination_data->p2p_partner_out[i] = diff > 0 ? diff : 0;
			}
		}
	}
}

/**
 * @brief Retrieves the MPI statistics of a statistics object and stores them in provided arrays.
 *
 * @param stats Pointer to the statistics object.
 * @param out_statistic_type Pointer to the array where the types of the statistics will be stored.
 * @param out_values Pointer to the array where the values of the statistics will be stored.
 * 
 * @return The number of statistics events recorded.
 */
unsigned int xtr_stats_MPI_get_values(xtr_runtime_stats_t *stats, INT32 *out_statistic_type, UINT64 *out_values)
{
	unsigned int nevents = 0;
	unsigned int num_partners;
	unsigned long long elapsed_time_in_mpi;

	if (TRACING_MPI_STATISTICS)
	{
		xtr_MPI_stats_t *mpi_stats = (xtr_MPI_stats_t *)stats;
		stats_mpi_thread_data_t *thread_data = mpi_stats->common_stats_field.data;
		if( thread_data != NULL)
		{
			out_values[nevents] = thread_data->p2p_communications;
			out_statistic_type[nevents++] = MPI_BURST_STATS_P2P_COUNT;
			out_values[nevents] = thread_data->p2p_bytes_sent;
			out_statistic_type[nevents++] =MPI_BURST_STATS_P2P_BYTES_SENT;
			out_values[nevents] = thread_data->p2p_bytes_recv;
			out_statistic_type[nevents++] =MPI_BURST_STATS_P2P_BYTES_RECV;
			out_values[nevents] = thread_data->collective_communications;
			out_statistic_type[nevents++] =MPI_BURST_STATS_COLLECTIVE_COUNT;
			out_values[nevents] = thread_data->collective_bytes_sent;
			out_statistic_type[nevents++] =MPI_BURST_STATS_COLLECTIVE_BYTES_SENT;
			out_values[nevents] = thread_data->collective_bytes_recv;
			out_statistic_type[nevents++] =MPI_BURST_STATS_COLLECTIVE_BYTES_RECV;
			out_values[nevents] = thread_data->collective_world_communications;
			out_statistic_type[nevents++] =MPI_BURST_STATS_COLLECTIVE_WORLD_COUNT;
			out_values[nevents] = thread_data->elapsed_time[COLLECTIVE];
			out_statistic_type[nevents++] =MPI_BURST_STATS_TIME_IN_COLLECTIVE;
			out_values[nevents] = thread_data->elapsed_time[P2P];
			out_statistic_type[nevents++] =MPI_BURST_STATS_TIME_IN_P2P;
			out_values[nevents] = thread_data->elapsed_time[OTHER];
			out_statistic_type[nevents++] =MPI_BURST_STATS_TIME_IN_OTHER;
			out_values[nevents] = thread_data->p2p_communications_out;
			out_statistic_type[nevents++] =MPI_BURST_STATS_P2P_OUTGOING_COUNT;
			out_values[nevents] = thread_data->p2p_communications_in;
			out_statistic_type[nevents++] =MPI_BURST_STATS_P2P_INCOMING_COUNT;
			out_values[nevents] = thread_data->others_count;
			out_statistic_type[nevents++] =MPI_BURST_STATS_OTHER_COUNT;

			elapsed_time_in_mpi = thread_data->elapsed_time[OTHER] + thread_data->elapsed_time[COLLECTIVE] + thread_data->elapsed_time[P2P];
			out_values[nevents] = elapsed_time_in_mpi;
			out_statistic_type[nevents++] = MPI_BURST_STATS_TIME_IN_MPI;

			num_partners = mpi_stats_get_num_partners(thread_data->p2p_partner_out);
			out_values[nevents] = num_partners;
			out_statistic_type[nevents++] =MPI_BURST_STATS_P2P_OUTGOING_PARTNERS_COUNT;
			num_partners = mpi_stats_get_num_partners(thread_data->p2p_partner_in);
			out_values[nevents] = num_partners;
			out_statistic_type[nevents++] =MPI_BURST_STATS_P2P_INCOMING_PARTNERS_COUNT;
		}
	}
	return nevents;
}

/**
 * @brief Retrieves the statistics with positive values and their corresponding types from a statistics object.
 * 
 * @param stats Pointer to the MPI statistics object.
 * @param out_statistic_type Pointer to the array to store statistic types.
 * @param out_values Pointer to the array to store statistic values.
 * @return unsigned int The number of positive values retrieved.
 */
unsigned int xtr_stats_MPI_get_positive_values(xtr_runtime_stats_t *stats, INT32 *out_statistic_type, UINT64 *out_values)
{
	unsigned int nevents = 0;
	unsigned int num_partners;
	unsigned long long elapsed_time_in_mpi;

	if (TRACING_MPI_STATISTICS && out_statistic_type != NULL && out_values != NULL)
	{
		xtr_MPI_stats_t *mpi_stats = (xtr_MPI_stats_t *)stats;
		stats_mpi_thread_data_t *thread_data = mpi_stats->common_stats_field.data;
		if(thread_data != NULL)
		{
			if (mpi_stats_is_reported(MPI_BURST_STATS_TIME_IN_P2P) && (out_values[nevents] = thread_data->elapsed_time[P2P]) > 0)
				out_statistic_type[nevents++] = MPI_BURST_STATS_TIME_IN_P2P;
			if (mpi_stats_is_reported(MPI_BURST_STATS_TIME_IN_COLLECTIVE) && (out_values[nevents] = thread_data->elapsed_time[COLLECTIVE]) > 0)
				out_statistic_type[nevents++] = MPI_BURST_STATS_TIME_IN_COLLECTIVE;
			if (mpi_stats_is_reported(MPI_BURST_STATS_TIME_IN_COLLECTIVE_WORLD) && (out_values[nevents] = thread_data->elapsed_time[COLLECTIVE_COMM_WORLD]) > 0)
				out_statistic_type[nevents++] = MPI_BURST_STATS_TIME_IN_COLLECTIVE_WORLD;
			if (mpi_stats_is_reported(MPI_BURST_STATS_TIME_IN_OTHER) && (out_values[nevents] = thread_data->elapsed_time[OTHER]) > 0)
				out_statistic_type[nevents++] = MPI_BURST_STATS_TIME_IN_OTHER;

			elapsed_time_in_mpi = thread_data->elapsed_time[OTHER] + thread_data->elapsed_time[COLLECTIVE] + thread_data->elapsed_time[P2P];
			if (mpi_stats_is_reported(MPI_BURST_STATS_TIME_IN_MPI) && (out_values[nevents] = elapsed_time_in_mpi) > 0)
				out_statistic_type[nevents++] = MPI_BURST_STATS_TIME_IN_MPI;
			if (mpi_stats_is_reported(MPI_BURST_STATS_P2P_BYTES_SENT) && (out_values[nevents] = thread_data->p2p_bytes_sent) > 0)
				out_statistic_type[nevents++] = MPI_BURST_STATS_P2P_BYTES_SENT;
			if (mpi_stats_is_reported(MPI_BURST_STATS_P2P_BYTES_RECV) && (out_values[nevents] = thread_data->p2p_bytes_recv) > 0)
				out_statistic_type[nevents++] = MPI_BURST_STATS_P2P_BYTES_RECV;
			if (mpi_stats_is_reported(MPI_BURST_STATS_P2P_COUNT) && (out_values[nevents] = thread_data->p2p_communications) > 0)
				out_statistic_type[nevents++] = MPI_BURST_STATS_P2P_COUNT;
			if (mpi_stats_is_reported(MPI_BURST_STATS_P2P_INCOMING_COUNT) && (out_values[nevents] = thread_data->p2p_communications_in) > 0)
				out_statistic_type[nevents++] = MPI_BURST_STATS_P2P_INCOMING_COUNT;
			if (mpi_stats_is_reported(MPI_BURST_STATS_P2P_OUTGOING_COUNT) && (out_values[nevents] = thread_data->p2p_communications_out) > 0)
				out_statistic_type[nevents++] = MPI_BURST_STATS_P2P_OUTGOING_COUNT;
			if (mpi_stats_is_reported(MPI_BURST_STATS_COLLECTIVE_BYTES_SENT) && (out_values[nevents] = thread_data->collective_bytes_sent) > 0)
				out_statistic_type[nevents++] = MPI_BURST_STATS_COLLECTIVE_BYTES_SENT;
			if (mpi_stats_is_reported(MPI_BURST_STATS_COLLECTIVE_BYTES_RECV) && (out_values[nevents] = thread_data->collective_bytes_recv) > 0)
				out_statistic_type[nevents++] = MPI_BURST_STATS_COLLECTIVE_BYTES_RECV;
			if (mpi_stats_is_reported(MPI_BURST_STATS_COLLECTIVE_COUNT) && (out_values[nevents] = thread_data->collective_communications) > 0)
				out_statistic_type[nevents++] = MPI_BURST_STATS_COLLECTIVE_COUNT;
			if (mpi_stats_is_reported(MPI_BURST_STATS_COLLECTIVE_WORLD_COUNT) && (out_values[nevents] = thread_data->collective_world_communications) > 0)
				out_statistic_type[nevents++] = MPI_BURST_STATS_COLLECTIVE_WORLD_COUNT;
			if (mpi_stats_is_reported(MPI_BURST_STATS_COLLECTIVE_WORLD_BYTES_RECV) && (out_values[nevents] = thread_data->collective_world_bytes_recv) > 0)
				out_statistic_type[nevents++] = MPI_BURST_STATS_COLLECTIVE_WORLD_BYTES_RECV;
			if (mpi_stats_is_reported(MPI_BURST_STATS_COLLECTIVE_WORLD_BYTES_SENT) && (out_values[nevents] = thread_data->collective_world_bytes_sent) > 0)
				out_statistic_type[nevents++] = MPI_BURST_STATS_COLLECTIVE_WORLD_BYTES_SENT;
			if (mpi_stats_is_reported(MPI_BURST_STATS_OTHER_COUNT) && (out_values[nevents] = thread_data->others_count) > 0)
				out_statistic_type[nevents++] = MPI_BURST_STATS_OTHER_COUNT;

			if (mpi_stats_is_reported(MPI_BURST_STATS_P2P_INCOMING_PARTNERS_COUNT))
			{
				num_partners = mpi_stats_get_num_partners(thread_data->p2p_partner_in);
				if ((out_values[nevents] = num_partners) > 0)
					out_statistic_type[nevents++] = MPI_BURST_STATS_P2P_INCOMING_PARTNERS_COUNT;
			}

			if (mpi_stats_is_reported(MPI_BURST_STATS_P2P_OUTGOING_PARTNERS_COUNT))
			{
				num_partners = mpi_stats_get_num_partners(thread_data->p2p_partner_out);
				if ((out_values[nevents] = num_partners) > 0)
					out_statistic_type[nevents++] = MPI_BURST_STATS_P2P_OUTGOING_PARTNERS_COUNT;
			}
		}
	}
	return nevents;
}


/**
 * @brief Retrieves the description table with all the ids and their labels.
 * 
 */
stats_info_t *xtr_stats_MPI_get_types_and_descriptions(void)
{
  return (stats_info_t *)&MPI_stats_info;
}

/**
 * UPDATE ROUTINES
 * These routines increase the statistics values of the different counters we keep track for MPI
 * These counters are divided into three categories: P2P, Collectives and Others.
 * They only touch the calling thread's accumulator.
*/

/**
 * @brief Updates MPI statistics regarding P2P communications
 */
void _xtr_stats_MPI_update_P2P(UINT64 begin_time, UINT64 end_time, int partner, int input_size, int output_size)
{
	if (TRACING_MPI_STATISTICS)
	{
		xtr_MPI_stats_t *thread_stats = mpi_stats_get_accumulator();
		if (thread_stats != NULL)
		{
			stats_mpi_thread_data_t *thread_data = thread_stats->common_stats_field.data;

			thread_data->elapsed_time[P2P] += end_time-begin_time;
			/* Weird cases: MPI_Sendrecv_Fortran_Wrapper */
			thread_data->p2p_communications ++;
			if (input_size)
			{
					thread_data->p2p_bytes_recv += input_size;
					thread_data->p2p_communications_in ++;
					if (partner != MPI_PROC_NULL && partner != MPI_ANY_SOURCE && 
							partner != MPI_UNDEFINED)
					{
							if (partner < mpi_stats_world_size)
									thread_data->p2p_partner_in[partner] ++;
					}
			}
			if (output_size)
			{
					thread_data->p2p_bytes_sent += output_size;
					thread_data->p2p_communications_out ++;
					if (partner != MPI_PROC_NULL && partner != MPI_ANY_SOURCE && 
							partner != MPI_UNDEFINED)
					{
							if (partner < mpi_stats_world_size)
									thread_data->p2p_partner_out[partner] ++;
					}
			}
			DEBUG_MSG("[TID:%d THD:%d] updated MPI P2P statistics. input_size %d output_size %d. acumulated = %d",
					TASKID, THREADID, input_size, output_size, thread_data->p2p_communications);
		}
	}
}

/**
 * @brief Updates MPI statistics regarding Collective communications
 */
void _xtr_stats_MPI_update_collective(UINT64 begin_time, UINT64 end_time, int input_size, int output_size, int comm_size)
{
	if (TRACING_MPI_STATISTICS)
	{
		xtr_MPI_stats_t *thread_stats = mpi_stats_get_accumulator();
		if (thread_stats != NULL)
		{
			stats_mpi_thread_data_t *thread_data = thread_stats->common_stats_field.data;

			thread_data->elapsed_time[COLLECTIVE] += end_time-begin_time;

			thread_data->collective_communications ++;
			if (input_size)
			{
					thread_data->collective_bytes_recv += input_size;
			}
			if (output_size)
			{
				thread_data->collective_bytes_sent += output_size;
			}
			DEBUG_MSG("[TID:%d THD:%d] updated MPI COLLECTIVE statistics. input_size %d output_size %d. aculumated %d",
				TASKID, THREADID, input_size, output_size, thread_data->collective_communications);

			if (mpi_stats_world_size == comm_size)
			{
				thread_data->elapsed_time[COLLECTIVE_COMM_WORLD] += end_time-begin_time;
				thread_data->collective_world_communications ++;
				if (input_size)
				{
					thread_data->collective_world_bytes_recv += input_size;
				}
				if (output_size)
				{
					thread_data->collective_world_bytes_sent += output_size;
				}
			}
		}
	}
}

/**
 * @brief Updates MPI statistics of the remaining runtime calls
 */
void _xtr_stats_MPI_update_other(UINT64 begin_time, UINT64 end_time )
{
	if (TRACING_MPI_STATISTICS)
	{
		xtr_MPI_stats_t *thread_stats = mpi_stats_get_accumulator();
		if (thread_stats != NULL)
		{
			stats_mpi_thread_data_t *thread_data = thread_stats->common_stats_field.data;

			thread_data->elapsed_time[OTHER] += end_time-begin_time;

			thread_data->others_count++;
			DEBUG_MSG("[TID:%d THD:%d] updated MPI OTHER statistics, acumulated  = %d ", 
				TASKID, THREADID, thread_data->others_count);
		}
	}
}

/**
 * @brief returns the number of partners present in a given partner vector
 */
static unsigned int mpi_stats_get_num_partners(int *partners_vector)
{
	unsigned int num_partners = 0;

	for (int i = 0; i < mpi_stats_world_size; i++)
	{
		if (partners_vector[i] > 0) num_partners++;
	}
	return num_partners;
}

/**
 * @brief Frees the memory allocated for an MPI statistics object.
 *
 * @param stats Pointer to the statistics object to be freed.
 */
void xtr_stats_MPI_free(xtr_runtime_stats_t *stats)
{
	xtr_MPI_stats_t *mpi_stats = (xtr_MPI_stats_t *)stats;
	stats_mpi_thread_data_t *thread_data = NULL;

	if (mpi_stats == NULL)
		return;

	thread_data = mpi_stats->common_stats_field.data;
	if (thread_data != NULL)
	{
		xfree(thread_data->p2p_partner_in);
		xfree(thread_data->p2p_partner_out);
		xfree(thread_data);
	}
	xfree(mpi_stats);
}

/**
 * @brief Prints the MPI statistics of a statistics object for debugging.
 *
 * @param stats Pointer to the statistics object to print.
 */
void xtr_print_debug_mpi_stats(xtr_runtime_stats_t *stats)
{
	stats_mpi_thread_data_t *thread_data = NULL;

	if (stats == NULL || stats->data == NULL)
		return;

	thread_data = (stats_mpi_thread_data_t *)stats->data;
  fprintf (stderr, PACKAGE_NAME " [DEBUG] [TID:%d THD:%d] MPI_stats: \n \
            p2p_bytes_sent: %d \n \
            p2p_bytes_recv: %d \n \
            collective_bytes_sent: %d \n \
            collective_bytes_recv: %d \n \
            p2p_communications: %d \n \
            collective_communications: %d \n \
            others_count: %d \n \
            p2p_communications_in: %d \n \
            p2p_communications_out: %d \n \
            elapsed time in OTHER: %lu \n \
            elapsed time in P2P: %lu \n \
            elapsed time in COLLECTIVE: %lu \n",
	    TASKID, THREADID,
	    thread_data->p2p_bytes_sent,
	    thread_data->p2p_bytes_recv,
	    thread_data->collective_bytes_sent,
	    thread_data->collective_bytes_recv,
	    thread_data->p2p_communications,
	    thread_data->collective_communications,
	    thread_data->others_count,
	    thread_data->p2p_communications_in,
	    thread_data->p2p_communications_out,
	    thread_data->elapsed_time[OTHER],
	    thread_data->elapsed_time[P2P],
	    thread_data->elapsed_time[COLLECTIVE]);
}
