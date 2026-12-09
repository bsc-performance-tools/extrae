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

#include "common.h"

#ifdef HAVE_SYS_TIME_H
# include <sys/time.h>
#endif
#ifdef HAVE_STRING_H
# include <string.h>
#endif
#ifdef HAVE_STRINGS_H
# include <strings.h>
#endif
#ifdef HAVE_STDLIB_H
# include <stdlib.h>
#endif

#include "utils.h"
#include "xalloc.h"
#include "events.h"
#include "clock.h"
#include "threadid.h"
#include "record.h"
#include "trace_macros.h"
#include "wrapper.h"
#include "stdio.h"
#include "xml-parse.h"
#include "common_hwc.h"
#include "misc_wrapper.h"
#if defined(ENABLE_PEBS_SAMPLING)
# include "sampling-intel-pebs.h"
#endif
#if defined(PAPI_COUNTERS)
# include "papi_hwc.h"
#endif

/*------------------------------------------------ Global Variables ---------*/
int HWCEnabled = FALSE;           /* Have the HWC been started? */

#if !defined(SAMPLING_SUPPORT)
int Reset_After_Read = TRUE;
#else
int Reset_After_Read = FALSE;
#endif

/* XXX: This variable should be defined at the Extrae core level */
int Trace_HWC_Enabled = TRUE;     /* Global variable that allows the gathering of HWC information */

HWC_Set_Count_t *CommonHWCs = NULL; /* To keep track in how many sets each counter appears */
int              AllHWCs    = 0;    /* Count of all the different counters from all sets   */

/*------------------------------------------------ Static Variables ---------*/

#if defined(PAPI_COUNTERS) && !defined(PAPIv3)
# error "-DNEW_HWC_SYSTEM requires PAPI v3 support"
#endif

struct HWC_Set_t *HWC_sets = NULL;
unsigned long long HWC_current_changeat = 0;
enum ChangeType_t HWC_current_changetype = CHANGE_NEVER;
enum ChangeTo_t HWC_current_changeto = CHANGE_SEQUENTIAL;
int HWC_num_sets = 0;
/* Count only the sets that rotate, the TopDown set is permanent. */
int HWC_num_rotating_sets = 0;
int TopDown_set_index = -1;

/* Get the HWC record from an existing tracing slot. */
HWC_thread_data_t *HWC_Get_Thread_Data (unsigned threadid)
{
	return get_thread_trace_data(threadid)->hwc;
}

/* Allocate missing HWC records for slots in [first, end). */
static void HWC_Prepare_Thread_Data (unsigned first, unsigned end)
{
	for (unsigned i = first; i < end; i++)
	{
		Extrae_thread_trace_data_t *thread = get_thread_trace_data(i);
		if (thread->hwc == NULL)
			thread->hwc = xmalloc_and_zero(sizeof(*thread->hwc));
	}
}

int HWC_TopDown_Enabled(void)
{
	return TopDown_set_index >= 0;
}
/**
 * Checks whether the module has been started and the HWC are counting
 * \return 1 if HWC's are enabled, 0 otherwise.
 */
int HWC_IsEnabled()
{
	return HWCEnabled;
}

/**
 * Returns the active counters set (0 .. n-1). 
 * \return The active counters set (0 .. n-1).
 */
int HWC_Get_Current_Set (int threadid)
{
	return HWC_Get_Thread_Data(threadid)->current_set;
}

/**
 * @brief Returns the number of counters in the rotating set active for a thread.
 *
 * Only rotating sets are considered. The TopDown set is excluded because 
 * they cannot be accumulated per region (e.g. in burst-mode statistics).
 *
 * @param threadid The thread whose current set is queried.
 * @return The number of counters in the thread's current rotating set, or 0 if
 *         there are no rotating sets (e.g. TopDown-only configurations).
 */
int HWC_Get_Num_Counters_In_Current_Set (int threadid)
{
	HWC_thread_data_t *hwc;
	int set;

	if (HWC_num_rotating_sets <= 0)
		return 0;

	hwc = HWC_Get_Thread_Data(threadid);
	if (hwc == NULL)
		return 0;

	set = hwc->current_set;
	if (set < 0 || set >= HWC_num_rotating_sets)
		return 0;
	return HWC_sets[set].num_counters;
}

/*
 * Returns the total number of sets.
 * \return The total number of sets. 
 */
int HWC_Get_Num_Sets ()
{
	return HWC_num_sets;
}

/**
 * Returns the Paraver IDs for the counters of the given set.
 * \param set_id The set identifier.
 * \param io_HWCParaverIds Buffer where the Paraver IDs will be stored. 
 * \return The number of counters in the given set. 
 */

int HWC_Get_Set_Counters_Ids (int set_id, int **io_HWCIds)
{
	int i=0, num_counters=0;
	int *HWCIds=NULL;

	num_counters = HWC_sets[set_id].num_counters;
    
	HWCIds = xmalloc(MAX_HWC_IN_SET * sizeof(int));

	for (i=0; i<num_counters; i++)
		HWCIds[i] = HWC_sets[set_id].counters[i];

	for (i = num_counters; i < MAX_HWC_IN_SET; i++)
		HWCIds[i] = NO_COUNTER;

	*io_HWCIds = HWCIds;
	return num_counters;
}

/**
 * @brief Retrieves the name of a counter at a given position within a set.
 *
 * When the active backend can resolve the counter code, the real counter name
 * (e.g. PAPI_TOT_INS) is returned; otherwise a generic "HWC_<code>" label is
 * produced.
 *
 * @param set_id          The set the counter belongs to (0 .. HWC_Get_Num_Sets()-1).
 * @param hwc_position    The position of the counter within the set (0 .. num_counters-1).
 * @param out_name_buffer Caller-owned buffer where the name is written.
 * @param buffer_size     Capacity of out_name_buffer in bytes.
 * @return 0 on success, -1 if the arguments are invalid or the set or position
 *         is out of range.
 */
int HWC_Get_Counter_Name (int set_id, int hwc_position, char *out_name_buffer, size_t buffer_size)
{
	if (out_name_buffer == NULL || buffer_size == 0 ||
	    set_id < 0 || set_id >= HWC_num_sets ||
	    hwc_position < 0 || hwc_position >= HWC_sets[set_id].num_counters)
	{
		return -1;
	}

	if (HWCBE_GET_COUNTER_NAME(HWC_sets[set_id].counters[hwc_position], out_name_buffer, buffer_size))
		return 0;

	snprintf(out_name_buffer, buffer_size, "HWC_%d", HWC_sets[set_id].counters[hwc_position]);
	return 0;
}

#include "../../merger/paraver/HardwareCounters.h" /* XXX: Include should be moved to common files? */

/* #ONLINE-HWC-IDS# 
 *        Passing NULL to GET_PARAVER_CODE_FOR_HWC makes not to consider the hash of the counter short name 
 *        to calculate the final Paraver type. This behavior differs with the merger, that always computes
 *        the hash to avoid counter id collisions with other ptasks. We can do this because the online mode
 *        is for the current ptask only, hence there aren't counter id collisions. However, the online mode 
 *        will select different types for the counters than the regular tracing. To unify this, the online 
 *        should pass the counter name as 2nd parameter, which can be found in the "static HWC_Definition_t *hwc_used" 
 *        struct in papi_hwc.c and pmapi_hwc.c, searching the corresponding event_code by HWCIds[i]. The
 *        HWC_Definition_t struct could be moved to common_hwc.c so as not to have multiple local copies, 
 *        or we could add a query function HWC_Get_Name_By_Id in the common API, implemented in each 
 *        PAPI/PMAPI/etc backends.
 */

void EnableTopDownCounters(unsigned level, int rank)
{
#if defined(PAPI_COUNTERS)
	HWCBE_PAPI_Add_TopDown_Set(level, rank);
#else
	(void)level;
	(void)rank;
#endif
}

/* Emit the packed TopDown events at the given timestamp. */
int HWC_Emit_TopDown_Counters(unsigned int tid, UINT64 time)
{
#if defined(PAPI_COUNTERS)
	return HWCBE_PAPI_Emit_TopDown_Counters(tid, time);
#else
	(void)tid;
	(void)time;
	return TRUE;
#endif
}

int HWC_Get_Set_Counters_ParaverIds (int set_id, int **io_HWCParaverIds)
{
	int i=0, num_counters=0;
	int *HWCIds=NULL;

	num_counters = HWC_Get_Set_Counters_Ids (set_id, &HWCIds);
	
	/* Convert PAPI/PMAPI Ids to Paraver Ids */
	for (i=0; i<num_counters; i++)
	{
		HWCIds[i] = GET_PARAVER_CODE_FOR_HWC(HWCIds[i], NULL /* See #ONLINE-HWC-IDS# */);
	}

    *io_HWCParaverIds = HWCIds;
    return num_counters;
}

/* Returns the index in which is stored the given counter in a set */
int HWC_Get_Position_In_Set (int set_id, int hwc_id)
{
	int i = 0, num_counters = 0;

    num_counters = HWC_sets[set_id].num_counters;

	for (i=0; i<num_counters; i++)
	{
		int cur_hwc_id;
		cur_hwc_id = GET_PARAVER_CODE_FOR_HWC(HWC_sets[set_id].counters[i], NULL /* See #ONLINE-HWC-IDS# */);
		if (cur_hwc_id == hwc_id) return i;
	}
	return -1;
}

/**
 * Stops the current set
 * \param thread_id The thread that changes the set. 
 */
void HWC_Stop_Current_Set (UINT64 time, int thread_id)
{
	/* If there are less than 2 sets, don't do anything! */
	if (HWC_num_rotating_sets > 0)
	{
		/* make sure we don't loose the current counter values */
		Extrae_counters_at_Time_Wrapper(time);

		/* Actually stop the counters */
		HWCBE_STOP_SET (time, HWC_Get_Thread_Data(thread_id)->current_set, thread_id);
	}
}

/**
 * Resumes the current set
 * \param thread_id The thread that changes the set. 
 */
void HWC_Start_Current_Set (UINT64 countglops, UINT64 time, int thread_id)
{
	/* If there are less than 2 sets, don't do anything! */
	if (HWC_num_rotating_sets > 0)
	{
		/* Actually start the counters */
		HWCBE_START_SET (countglops, time, HWC_Get_Thread_Data(thread_id)->current_set, thread_id);
	}
}

/**
 * Stops the current set and starts reading the next one.
 * \param thread_id The thread that changes the set. 
 */
void HWC_Start_Next_Set (UINT64 countglops, UINT64 time, int thread_id)
{

	/* If there are less than 2 sets, don't do anything! */
	if (HWC_num_rotating_sets > 1)
	{
		HWC_Stop_Current_Set (time, thread_id);
		
		/* Move to the next set */
		HWC_thread_data_t *hwc = HWC_Get_Thread_Data(thread_id);
		if (HWC_current_changeto == CHANGE_SEQUENTIAL)
			hwc->current_set = (hwc->current_set + 1) % HWC_num_rotating_sets;
		else if (HWC_current_changeto == CHANGE_RANDOM)
			hwc->current_set = xtr_random() % HWC_num_rotating_sets;

		HWC_Start_Current_Set (countglops, time, thread_id);
	}
}

/** 
 * Stops the current set and starts reading the previous one.
 * \param thread_id The thread that changes the set.
 */
void HWC_Start_Previous_Set (UINT64 countglops, UINT64 time, int thread_id)
{
	/* If there are less than 2 sets, don't do anything! */
	if (HWC_num_rotating_sets > 1)
	{
		HWC_Stop_Current_Set (time, thread_id);

		/* Move to the previous set */
		HWC_thread_data_t *hwc = HWC_Get_Thread_Data(thread_id);
		if (HWC_current_changeto == CHANGE_SEQUENTIAL)
			hwc->current_set = hwc->current_set < 1 ? HWC_num_rotating_sets - 1 : hwc->current_set - 1;
		else if (HWC_current_changeto == CHANGE_RANDOM)
			hwc->current_set = xtr_random() % HWC_num_rotating_sets;

		HWC_Start_Current_Set (countglops, time, thread_id);
	}
}

/** 
 * Changes the current set for the given thread, depending on the number of global operations.
 * \param count_glops Counts how many global operations have been executed so far 
 * \param time Timestamp where the set change is checked
 * \param thread_id The thread identifier.
 * \return 1 if the set is changed, 0 otherwise.
 */

static inline int CheckForHWCSetChange_GLOPS (UINT64 countglops, UINT64 time, int threadid)
{
	int ret = 0;

	if (HWC_current_changeat != 0)
	{
		if (HWC_Get_Thread_Data(threadid)->glopsbegin + HWC_current_changeat <= countglops)
		{
			HWC_Start_Next_Set (countglops, time, threadid);
			ret = 1;
		}
	}
	return ret;
}

/** 
 * Changes the current set for the given thread, depending on the time that has passed. 
 * \param time Timestamp where the set change is checked
 * \param thread_id The thread identifier.
 * \return 1 if the set is changed, 0 otherwise.
 */
static inline int CheckForHWCSetChange_TIME (UINT64 countglops, UINT64 time, int threadid)
{
	int ret = 0;

	if (HWC_Get_Thread_Data(threadid)->timebegin + HWC_current_changeat < time)
	{
		HWC_Start_Next_Set (countglops, time, threadid);
		ret = 1;
	}
	return ret;
}

/**
 * Checks for pending set changes of the given thread.
 * \param count_glops Counts how many global operations have been executed so far 
 * \param time Timestamp where the set change is checked
 * \param thread_id The thread identifier.
 * \return 1 if the set is changed, 0 otherwise.
 */
int HWC_Check_Pending_Set_Change (UINT64 countglops, UINT64 time, int thread_id)
{
	if (HWC_current_changetype == CHANGE_GLOPS)
		return CheckForHWCSetChange_GLOPS(countglops, time, thread_id);
	else if (HWC_current_changetype == CHANGE_TIME)
		return CheckForHWCSetChange_TIME(countglops, time, thread_id);
	else
		return 0;
}

/** 
 * Initializes the hardware counters module.
 * \param options Configuration options.
 */
void HWC_Initialize (int options)
{
	unsigned num_threads = Backend_getMaximumOfThreads();

	HWC_Prepare_Thread_Data (0, num_threads);

	HWCBE_INITIALIZE(options);
}

/**
 * Deallocates memory allocated by the routines in this module
 */
void HWC_CleanUp (unsigned nthreads)
{
	if (HWC_num_sets > 0)
		HWCBE_CLEANUP_COUNTERS_THREAD(nthreads);

	/* Skip missing slots and slots without HWC data.
	 * Clear each HWC pointer after freeing its record.
	 */
	for (unsigned i = 0; i < nthreads; i++)
	{
		Extrae_thread_trace_data_t *thread = get_thread_trace_data(i);
		if (thread != NULL && thread->hwc != NULL)
		{
			xfree (thread->hwc);
			thread->hwc = NULL;
		}
	}
}

/**
 * Starts reading counters.
 * \param num_threads Total number of threads.
 */
void HWC_Start_Counters (int num_threads, UINT64 time, int forked)
{
	int i;

	/* If no counter sets are configured, there is nothing to start. */
	if (HWC_num_sets <= 0)
		return;

	/* Make sure each thread has an HWC record before starting counters. */
	HWC_Prepare_Thread_Data (0, num_threads);
	if (!forked)
	{
		HWC_num_rotating_sets = HWC_num_sets - HWC_TopDown_Enabled();
		HWCEnabled = TRUE;
	}

	/* Init counters for thread 0 */
	HWCEnabled = HWCBE_START_COUNTERS_THREAD (time, 0, forked);

	/* Copy thread 0's start time and global operation count to the other threads.
	 * Each thread keeps its own selected counter set.
	 */
	HWC_thread_data_t *main_hwc = HWC_Get_Thread_Data(0);
	for (i = 1; i < num_threads; i++)
	{
		HWC_thread_data_t *hwc = HWC_Get_Thread_Data(i);
		hwc->timebegin = main_hwc->timebegin;
		hwc->glopsbegin = main_hwc->glopsbegin;
	}
}

/** 
 * Prepares storage for new threads before they can read counters.
 * \param old_num_threads Previous number of threads.
 * \param new_num_threads New number of threads.
 */
void HWC_Restart_Counters (int old_num_threads, int new_num_threads)
{
#if defined(PAPI_COUNTERS)
	for (int i = 0; i < HWC_num_sets; i++)
		HWCBE_PAPI_Allocate_eventsets_per_thread (i, old_num_threads, new_num_threads);
#endif

	if (HWC_num_sets > 0)
		HWC_Prepare_Thread_Data (old_num_threads, new_num_threads);
}

/**
 * Parses the XML configuration and setups the sets distribution.
 * \param task_id The task identifier.
 * \param num_tasks Total number of tasks.
 * \param distribution The user defined distribution scheme.
 */
void
HWC_Parse_XML_Config (int task_id, int num_tasks, char *distribution)
{
	unsigned threadid = 0;

	/* Do this if we have more than 1 counter set */
	if (HWC_num_rotating_sets > 1)
	{
		if (strncasecmp (distribution, "random", 6) == 0)
		{
			int i;
			unsigned long long rset;

			rset = xtr_random() % HWC_num_rotating_sets;

			HWC_current_changeto = CHANGE_RANDOM;

			for(threadid=0; threadid<Backend_getMaximumOfThreads(); threadid++) 
				HWC_Get_Thread_Data(threadid)->current_set = rset;

			if (task_id == 0)
				fprintf (stdout, PACKAGE_NAME": Starting distribution hardware counters set is established to 'random'\n");
		}
		else if (strncasecmp (distribution, "cyclic", 6) == 0)
		{
			/* Sets are distributed among tasks like:
			0 1 2 3 .. n-1 0 1 2 3 .. n-1  0 1 2 3 ... */
			for(threadid=0; threadid<Backend_getMaximumOfThreads(); threadid++) 
				HWC_Get_Thread_Data(threadid)->current_set = task_id % HWC_num_rotating_sets;

			if (task_id == 0)
				fprintf (stdout, PACKAGE_NAME": Starting distribution hardware counters set is established to 'cyclic'\n");
		}
		else if (strncasecmp (distribution, "thread-cyclic", 13) == 0)
		{
			unsigned maxThreads;
			/* Sets are distributed among threads like:
			0 1 2 3 .. n-1 0 1 2 3 .. n-1  0 1 2 3 ... */
			maxThreads = Backend_getMaximumOfThreads();
			for(threadid=0; threadid<maxThreads; threadid++)
			{
				HWC_Get_Thread_Data(threadid)->current_set = (maxThreads * task_id + threadid) % HWC_num_rotating_sets;
			}

			if (task_id == 0)
				fprintf (stdout, PACKAGE_NAME": Starting distribution hardware counters set is established to 'thread_cyclic'\n");
		}
		else if (strncasecmp (distribution, "block", 5) == 0)
		{
			/* Sets are distributed among tasks in a 
			0 0 0 0 .. 1 1 1 1 .... n-1 n-1 n-1 n-1  
			fashion */

			/* a/b rounded to highest is (a+b-1)/b */
			int BlockDivisor = (num_tasks+HWC_num_rotating_sets-1) / HWC_num_rotating_sets;
			for(threadid=0; threadid<Backend_getMaximumOfThreads(); threadid++) 
			{
				if (BlockDivisor > 0)
					HWC_Get_Thread_Data(threadid)->current_set = task_id / BlockDivisor;
				else
					HWC_Get_Thread_Data(threadid)->current_set = 0;
			}

			if (task_id == 0)
				fprintf (stdout, PACKAGE_NAME": Starting distribution hardware counters set is established to 'block'\n");
		}
		else
		{
			/* Did the user placed a fixed value? */
			int value = atoi (distribution);
			if (value == 0)
			{
				if (task_id == 0)
					fprintf (stderr, PACKAGE_NAME": Warning! Cannot identify '%s' as a valid starting distribution set on the CPU counters. Setting to the first one.\n", distribution);
				for(threadid=0; threadid<Backend_getMaximumOfThreads(); threadid++)
					HWC_Get_Thread_Data(threadid)->current_set = 0;
			}
			else
				for(threadid=0; threadid<Backend_getMaximumOfThreads(); threadid++)
					HWC_Get_Thread_Data(threadid)->current_set = (HWC_num_rotating_sets<value-1)?HWC_num_rotating_sets:value-1;
		}
	}
}

/**
 * Parses the environment variables configuration (intended for executions without XML support).
 * \param task_id The task identifier.
 */
void HWC_Parse_Env_Config (int task_id)
{
    int numofcounters;
    char **setofcounters;

    numofcounters = __Extrae_Utils_explode (getenv("EXTRAE_COUNTERS"), ",", &setofcounters);
    HWC_Add_Set (1, task_id, numofcounters, setofcounters, getenv("EXTRAE_COUNTERS_DOMAIN"), 0, 0, 0, NULL, 0);
}

/** 
 * Reads counters for the given thread and stores the values in the given buffer. 
 * \param tid The thread identifier.
 * \param time When did the event occurred (if so)
 * \param store_buffer Buffer where the counters will be stored.
 * \return 1 if counters were read successfully, 0 otherwise.
 */
int HWC_Read (unsigned int tid, UINT64 time, long long *store_buffer)
{
	int read_ok = FALSE, reset_ok = FALSE; 

	if (HWCEnabled)
	{
		if (!HWC_Get_Thread_Data(tid)->initialized)
			HWCBE_START_COUNTERS_THREAD(time, tid, FALSE);
		TOUCH_LASTFIELD( store_buffer );

		read_ok = HWCBE_READ (tid, store_buffer);
		reset_ok = (Reset_After_Read ? HWCBE_RESET (tid) : TRUE);
	}
	return (HWCEnabled && read_ok && reset_ok);
}

/**
 * Resets the counters of the given thread.
 * \param tid The thread identifier.
 * \return 1 if success, 0 otherwise.
 */
int HWC_Reset (unsigned int tid)
{
	return ((HWCEnabled) ? HWCBE_RESET (tid) : 0);
}

/**
 * Returns whether counters are reset after reads 
 * \return 1 if counters are reset, 0 otherwise
 */
int HWC_Resetting ()
{
	return Reset_After_Read;
}

/**
 * Accumulates the counters of the given thread in a buffer.
 * \param tid The thread identifier.
 * \param time When did the event occurred (if so)
 * \return 1 if success, 0 otherwise.
 */
int HWC_Accum (unsigned int tid, UINT64 time)
{
	int accum_ok = FALSE; 

	if (HWCEnabled && HWC_num_rotating_sets > 0)
	{
		if (!HWC_Get_Thread_Data(tid)->initialized)
			HWCBE_START_COUNTERS_THREAD(time, tid, FALSE);
		TOUCH_LASTFIELD( HWC_Get_Thread_Data(tid)->accumulated );

#if defined(SAMPLING_SUPPORT)
		/* If sampling is enabled, the counters are always in "accumulate" mode
		   because PAPI_reset is not called */
		accum_ok = HWCBE_READ (tid, HWC_Get_Thread_Data(tid)->accumulated);
#else
		accum_ok = HWCBE_ACCUM (tid, HWC_Get_Thread_Data(tid)->accumulated);
#endif

		HWC_Get_Thread_Data(tid)->accumulated_valid = TRUE;
	}
	return (HWCEnabled && accum_ok);
}

/**
 * Sets to zero the counters accumulated for the given thread.
 * \param tid The thread identifier.
 * \return 1 if success, 0 otherwise.
 */
int HWC_Accum_Reset (unsigned int tid)
{
	if (HWCEnabled)
	{
		HWC_Get_Thread_Data(tid)->accumulated_valid = FALSE;
		xmemset(HWC_Get_Thread_Data(tid)->accumulated, 0, MAX_HWC * sizeof(long long));
		return 1;
	}
	else return 0;
}

/** Returns whether Accumulated_HWC contains valid values or not */
int HWC_Accum_Valid_Values (unsigned int tid) 
{
	return ( HWCEnabled ? HWC_Get_Thread_Data(tid)->accumulated_valid : 0 );
}

/** 
 * Copy the counters accumulated for the given thread to the given buffer.
 * \param tid The thread identifier.
 * \param store_buffer Buffer where the accumulated counters will be copied. 
 */ 
int HWC_Accum_Copy_Here (unsigned int tid, long long *store_buffer)
{
	if (HWCEnabled)
	{
		memcpy(store_buffer, HWC_Get_Thread_Data(tid)->accumulated, MAX_HWC * sizeof(long long));
		return 1;
	}
	else return 0;
}

/**
 * Add the counters accumulated for the given thread to the given buffer.
 * \param tid The thread identifier.
 * \param store_buffer Buffer where the accumulated counters will be added. 
 */
int HWC_Accum_Add_Here (unsigned int tid, long long *store_buffer)
{
	int i;

	if (HWCEnabled)
	{
		HWC_thread_data_t *hwc = HWC_Get_Thread_Data(tid);

		for (i = 0; i < MAX_HWC; i++)
		{
			store_buffer[i] += hwc->accumulated[i];
		}
		return 1;
	}
	else return 0;
}

/**
 * Configures a new set of counters.
 */
int HWC_Add_Set (int pretended_set, int rank, int ncounters, char **counters,
	char *domain, char *change_at_globalops, char *change_at_time,
	int num_overflows, char **overflow_counters, unsigned long long *overflow_values)
{
  int i                = 0;
  int counters_per_set = 0;
  int new_set          = 0;

  counters_per_set = HWCBE_ADD_SET (pretended_set, rank, ncounters, counters, domain, change_at_globalops, change_at_time, num_overflows, overflow_counters, overflow_values);
  new_set          = HWC_Get_Num_Sets() - 1;
  HWC_num_rotating_sets = HWC_num_sets - HWC_TopDown_Enabled();

  /* Count for each counter in how many sets appears */
  for (i=0; new_set != TopDown_set_index && i<counters_per_set; i++)
  {
    int j      = 0;
    int found  = 0;
    int hwc_id = HWC_sets[new_set].counters[i];

    while ((!found) && (j < AllHWCs))
    {
      if (CommonHWCs[j].hwc_id == hwc_id)
      {
        CommonHWCs[j].sets_count ++;
        found = 1;
      }
      j ++;
    }
    if (!found)
    {
      CommonHWCs = (HWC_Set_Count_t *)xrealloc(CommonHWCs, (AllHWCs + 1) * sizeof(HWC_Set_Count_t));
      CommonHWCs[ AllHWCs ].hwc_id     = hwc_id;
      CommonHWCs[ AllHWCs ].sets_count = 1;

      AllHWCs ++;
    }
  } 
  return counters_per_set;
}

/** 
 * Configures the hwc change time frequency (forces the change_type to CHANGE_TIME!)
 * \param set The HWC set to configure.
 * \param ns The new frequency (in ns).
 */
void HWC_Set_ChangeAtTime_Frequency (int set, unsigned long long ns)
{
	if ((set >= 0) && (set < HWC_Get_Num_Sets()) && (ns > 0))
	{
		HWC_sets[set].change_type = CHANGE_TIME;
		HWC_sets[set].change_at = ns;
	}
	HWC_current_changetype = CHANGE_TIME;
}


/**
 * Returns 1 if the counter specificed by its set_id and index is common to all sets; 0 otherwise.
 */
int HWC_IsCommonToAllSets(int set_id, int hwc_index)
{
  int i = 0;
  int hwc_id = HWC_sets[set_id].counters[hwc_index];

  for (i=0; i<AllHWCs; i++)
  {
    if (CommonHWCs[i].hwc_id == hwc_id)
    {
      if (CommonHWCs[i].sets_count == HWC_num_rotating_sets)
      {
        return 1;
      }
    }
  }
  return 0;
}

/**
 * Returns how many counters are common to all sets 
 */
int HWC_GetNumberOfCommonCounters(void)
{
  int i           = 0;
  int common_hwcs = 0;

  for (i=0; i<AllHWCs; i++)
  {
    if (CommonHWCs[i].sets_count == HWC_num_rotating_sets)
    {
      common_hwcs ++;
    }
  }
  return common_hwcs;
}
