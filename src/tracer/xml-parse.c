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

static char UNUSED rcsid[] = "$Id$";

#if defined(HAVE_XML2)

#include <libxml/xmlmemory.h>
#include <libxml/parser.h>

#ifdef HAVE_STRING_H
# include <string.h>
#endif
#ifdef HAVE_STDIO_H
# include <stdio.h>
#endif
#ifdef HAVE_STDLIB_H
# include <stdlib.h>
#endif
#ifdef HAVE_UNISTD_H
# include <unistd.h>
#endif
#ifdef HAVE_FCNTL_H
# include <fcntl.h>
#endif
#ifdef HAVE_SIGNAL_H
# include <signal.h>
#endif
#if defined(MPI_SUPPORT)
# ifdef HAVE_MPI_H
#  include <mpi.h>
# endif
#endif
#ifdef HAVE_MALLOC_H
# include <malloc.h>
#endif

#include "utils.h"
#include "xalloc.h"
#include "hwc.h"
#include "xml-parse.h"
#include "change_mode.h"
#include "wrapper.h"
#include "signals.h"
#if defined(MPI_SUPPORT)
# include "mpi_interface.h"
# include "mpi_wrapper.h"
#endif
#if defined(OMP_SUPPORT) || defined(SMPSS_SUPPORT)
# include "omp-common.h"
# include "omp-probe.h"
#endif
#if defined(NEW_OMP_SUPPORT)
# include "omp_common.h"
#endif
#include "UF_gcc_instrument.h"
#include "UF_xl_instrument.h"
#if defined(HAVE_ONLINE)
# include "OnlineConfig.h"
# include "xml-parse-online.h"
#endif
#if defined(OPENCL_SUPPORT)
# include "opencl_probe.h"
#endif
#if defined(CUDA_SUPPORT)
# include "gpu_common.h"
# include "gpu_probe.h"
#endif
#if defined(HIP_SUPPORT)
# include "gpu_common.h"
# include "gpu_probe.h"
#endif
#if defined(GASPI_SUPPORT)
# include "gaspi_probe.h"
#endif
#if defined(SAMPLING_SUPPORT)
# include "sampling-common.h"
# include "sampling-timer.h"
#endif
#if defined(ENABLE_PEBS_SAMPLING)
# include "sampling-intel-pebs.h"
#endif
#if defined(PTHREAD_SUPPORT)
# include "pthread_probe.h"
#endif
#if defined(INSTRUMENT_IO)
# include "io_wrapper.h"
#endif
#if defined(OPENACC_SUPPORT)
# include "openacc_wrapper.h"
#endif
#include "malloc_probe.h"
#include "stats_types.h"
#if defined(HAVE_BURST)
# include "stats_module.h"
#endif

/* Some global (but local in the module) variables */
static char *temporal_d = NULL, *final_d = NULL;
static int TracePrefixFound = FALSE;

/**********************************************************************
    WRAPPERS for
     xmlNodeListGetString
    and
     xmlGetProp

    If they reference a environment variable (using XML_ENVVAR_CHARACTER)
    get its value from the environment.
**********************************************************************/

static xmlChar * deal_xmlChar_env (int rank, xmlChar *str)
{
	xmlChar *tmp;
	int i;
	int initial = 0;
	int sublen = 0;
	int length = xmlStrlen (str);
	int final = length;

	/* First get rid of the leading and trailing white spaces */
	for (i = 0; i < length; i++)
		if (!__Extrae_Utils_is_Whitespace (str[i]))
			break;
	initial = i;
	for (; final-1 >= i; final--)
		if (!__Extrae_Utils_is_Whitespace (str[final-1]))
			break;

	sublen = final - initial;

	tmp = xmlStrsub (str, initial, sublen);

	if (sublen > 0)
	{
		/* If the string is wrapped by XML_ENVVAR_CHARACTER, perform a getenv and
		   return its result */
		if (sublen > 1 && tmp[0] == XML_ENVVAR_CHARACTER && tmp[sublen-1] == XML_ENVVAR_CHARACTER)
		{
			char tmp2[sublen];
			xmemset (tmp2, 0, sublen);
			strncpy (tmp2, (const char*) &tmp[1], sublen-2);

			if (getenv (tmp2) == NULL)
			{
				mfprintf (stderr, PACKAGE_NAME": Environment variable %s is not defined!\n", tmp2);
				return NULL;
			}
			else
			{
				if (strlen(getenv(tmp2)) == 0)
				{
					mfprintf (stderr, PACKAGE_NAME": Environment variable %s is set but empty!\n", tmp2);
					return NULL;
				}
				else
					return xmlCharStrdup (getenv(tmp2));
			}
		}
		else
			return tmp;
	}
	else
		return tmp;
}

static xmlChar * xmlNodeListGetString_env (int rank, xmlDocPtr doc, xmlNodePtr list, int inLine)
{
	xmlChar *tmp;

	tmp = xmlNodeListGetString (doc, list, inLine);
	if (tmp != NULL)
	{
		xmlChar *tmp2;
		tmp2 = deal_xmlChar_env (rank, tmp);
		XML_FREE(tmp);
		return tmp2;
	}
	else
		return NULL;
}

static xmlChar* xmlGetProp_env (int rank, xmlNodePtr node, xmlChar *attribute)
{
	xmlChar *tmp;

	tmp = xmlGetProp (node, attribute);
	if (tmp != NULL)
	{
		xmlChar *tmp2;
		tmp2 = deal_xmlChar_env (rank, tmp);
		XML_FREE(tmp);
		return tmp2;
	}
	else
		return NULL;	
}

#if defined(MPI_SUPPORT) || defined(OMP_SUPPORT) || defined(SMPSS_SUPPORT) || defined(NEW_OMP_SUPPORT)
/*
 * Configure the runtime statistics of a 'group' <mpi> or <openmp>:
 * <runtime-statistics enabled="yes|no">NAME[,NAME...]</runtime-statistics>
 * The body is a comma-separated list of statistic names (case-insensitive).
 * An empty body selects every statistic.
 */
static void Parse_XML_RuntimeStatistics (int rank, xmlDocPtr xmldoc, xmlNodePtr current_tag, enum stats_group group)
{
	const xmlChar *parent_name = current_tag->parent->name;
#if defined(HAVE_BURST)
	int burst_type = (group == MPI_STATS_GROUP) ? TM_BURST_MPI_STATISTICS : TM_BURST_OMP_STATISTICS;
	xmlChar *enabled = xmlGetProp_env (rank, current_tag, TRACE_ENABLED);

	if (enabled == NULL || !xmlStrcasecmp (enabled, xmlYES))
	{
		char *metrics = (char *) xmlNodeListGetString_env (rank, xmldoc, current_tag->xmlChildrenNode, 1);
		char **tokens = NULL;
		int ntokens = __Extrae_Utils_explode (metrics, ",", &tokens);
		int num_requested_metrics = 0;
		int nselected = 0;

		/*
		 * Count how many metric names the user actually wrote in the tag body.
		 * __Extrae_Utils_explode trims each token, so there could be
		 * empty strings that must not count.
		 */
		for (int i = 0; i < ntokens; ++i)
		{
			if (tokens[i] != NULL && tokens[i][0] != '\0')
			{
				++num_requested_metrics;
			}
		}

		// If no name is left (empty or whitespace-only body), every statistic of the runtime is reported.
		nselected = xtr_stats_set_metrics_to_report (tokens, (num_requested_metrics == 0) ? ENABLE_ALL_METRICS : ntokens, group);

		if (nselected < 0)
		{
			mfprintf (stderr, PACKAGE_NAME": Warning! <%s> tag at <%s> level will be ignored. This library does not support %s statistics.\n",
			    TRACE_RUNTIME_STATISTICS, parent_name, parent_name);
			TMODE_setBurstStatistics (burst_type, FALSE);
		}
		else if (nselected == 0)
		{
			mfprintf (stderr, PACKAGE_NAME": Warning! No known statistic listed in <%s> at <%s> level. These statistics will be disabled.\n",
			    TRACE_RUNTIME_STATISTICS, parent_name);
			TMODE_setBurstStatistics (burst_type, FALSE);
		}
		else
		{
			if (num_requested_metrics == 0)
			{
				mfprintf (stdout, PACKAGE_NAME": Reporting all <%s> runtime statistics.\n", parent_name);
			}
			else
			{
				mfprintf (stdout, PACKAGE_NAME": Reporting %d <%s> runtime statistics.\n", nselected, parent_name);
			}
			TMODE_setBurstStatistics (burst_type, TRUE);
		}

		for (int i = 0; i < ntokens; ++i)
		{
			xfree (tokens[i]);
		}
		xfree (tokens);
		XML_FREE(metrics);
	}
	else
	{
		TMODE_setBurstStatistics (burst_type, FALSE);
	}

	XML_FREE(enabled);
#else
	UNREFERENCED_PARAMETER(xmldoc);
	UNREFERENCED_PARAMETER(group);
	mfprintf (stdout, PACKAGE_NAME": <%s> tag at <%s> level will be ignored. This library does not support burst mode.\n",
	    TRACE_RUNTIME_STATISTICS, parent_name);
#endif
}
#endif

#if defined(MPI_SUPPORT)
/* Configure MPI related parameters */
static void Parse_XML_MPI (int rank, xmlDocPtr xmldoc, xmlNodePtr current_tag)
{
	xmlNodePtr tag;

	/* Parse all TAGs, and annotate them to use them later */
	tag = current_tag->xmlChildrenNode;
	while (tag != NULL)
	{
		/* Skip coments */
		if (!xmlStrcasecmp (tag->name, xmlCOMMENT) || !xmlStrcasecmp (tag->name, xmlTEXT))
		{
		}
		/* Shall we gather counters in the MPI calls? */
		else if (!xmlStrcasecmp (tag->name, TRACE_COUNTERS))
		{
			xmlChar *enabled = xmlGetProp_env (rank, tag, TRACE_ENABLED);
			tracejant_hwc_mpi = enabled != NULL && !xmlStrcasecmp (enabled, xmlYES);
#if USE_HARDWARE_COUNTERS
			mfprintf (stdout, PACKAGE_NAME": MPI routines will %scollect HW counters information.\n", tracejant_hwc_mpi?"":"NOT ");
#else
			mfprintf (stdout, PACKAGE_NAME
			    ": <%s> tag at <MPI> level will be ignored."
			    " This library does not support CPU HW counters.\n",
			    TRACE_COUNTERS);
			tracejant_hwc_mpi = FALSE;
#endif
			XML_FREE(enabled);
		}
		else if (!xmlStrcasecmp (tag->name, TRACE_MPI_COMM_CALLS))
		{
			xmlChar *enabled = xmlGetProp_env (rank, tag, TRACE_ENABLED);
			capture_mpi_comm_calls = enabled != NULL && !xmlStrcasecmp (enabled, xmlYES);
			mfprintf (stdout, PACKAGE_NAME": %s MPI_Comm_* calls will be %s.\n", 
			          (capture_mpi_comm_calls ? "All" : "Some"),
			          (capture_mpi_comm_calls ? "traced" : "excluded")); 
			XML_FREE(enabled);
		}
		/* Which MPI statistics shall be reported? */
		else if (!xmlStrcasecmp (tag->name, TRACE_RUNTIME_STATISTICS))
		{
			Parse_XML_RuntimeStatistics (rank, xmldoc, tag, MPI_STATS_GROUP);
		}
		else
		{
			mfprintf (stderr, PACKAGE_NAME": XML unknown tag '%s' at <MPI> level\n", tag->name);
		}

		tag = tag->next;
	}
}
#endif

#if defined(GASPI_SUPPORT)
/* Configure GASPI related parameters */
static void Parse_XML_GASPI(int rank, xmlNodePtr current_tag)
{
	xmlNodePtr tag;

	/* Parse all TAGs and annotate them for later use */
	tag = current_tag->xmlChildrenNode;
	while (tag != NULL)
	{
		/* Skip comments */
		if (!xmlStrcasecmp(tag->name, xmlCOMMENT) ||
		    !xmlStrcasecmp(tag->name, xmlTEXT))
		{
		}
		/* Shall we gather counters in GASPI calls? */
		else if (!xmlStrcasecmp(tag->name, TRACE_COUNTERS))
		{
			xmlChar *enabled = xmlGetProp_env(rank, tag, TRACE_ENABLED);
			Extrae_set_trace_GASPI_HWC(enabled != NULL && !xmlStrcasecmp(enabled, xmlYES));
#if USE_HARDWARE_COUNTERS
			mfprintf(stdout, PACKAGE_NAME
			    ": GASPI routines will %scollect HW counters information.\n",
			    Extrae_get_trace_GASPI_HWC()?"":"NOT ");
#else
			mfprintf(stdout, PACKAGE_NAME
			    ": <%s> tag at <GASPI> level will be ignored."
			    "This library does not support CPU HW counters.\n",
			    TRACE_COUNTERS);
			Extrae_set_trace_GASPI_HWC(FALSE);
#endif
			XML_FREE(enabled);
		} else
		{
			mfprintf(stderr, PACKAGE_NAME
			    ": XML unknown tag '%s' at <GASPI> level\n",
			    tag->name);
		}

		tag = tag->next;
	}
}
#endif

#if defined(SAMPLING_SUPPORT)
static void Parse_XML_Sampling (int rank, xmlNodePtr current_tag)
{
	xmlChar *period = xmlGetProp_env (rank, current_tag, TRACE_PERIOD);
	xmlChar *variability = xmlGetProp_env (rank, current_tag, TRACE_VARIABILITY);
	xmlChar *clocktype = xmlGetProp_env (rank, current_tag, TRACE_TYPE);

	if (period != NULL)
	{
		unsigned long long sampling_period = __Extrae_Utils_getTimeFromStr ((const char*)period,
			"<sampling period=\"..\" />",
		    rank);
		unsigned long long sampling_variability = 0;
		if (variability != NULL)
			sampling_variability = __Extrae_Utils_getTimeFromStr ((const char*) variability,
			  "<sampling variability=\"..\" />",
			  rank);

		if (sampling_period != 0)
		{
			if (clocktype != NULL)
			{
				if (!xmlStrcasecmp (clocktype, (const xmlChar*) "DEFAULT"))
					setTimeSampling (sampling_period, sampling_variability, SAMPLING_TIMING_DEFAULT);
				else if (!xmlStrcasecmp (clocktype, (const xmlChar*) "REAL"))
					setTimeSampling (sampling_period, sampling_variability, SAMPLING_TIMING_REAL);
				else if (!xmlStrcasecmp (clocktype, (const xmlChar*) "VIRTUAL"))
					setTimeSampling (sampling_period, sampling_variability, SAMPLING_TIMING_VIRTUAL);
				else if (!xmlStrcasecmp (clocktype, (const xmlChar*) "PROF"))
					setTimeSampling (sampling_period, sampling_variability, SAMPLING_TIMING_PROF);
				else 
					mfprintf (stderr, "Extrae: Warning! Value '%s' <sampling type=\"..\" /> is unrecognized. Using default clock.\n", clocktype);					
			}
			else	
				setTimeSampling (sampling_period, sampling_variability, SAMPLING_TIMING_DEFAULT);

			mfprintf (stdout, "Extrae: Sampling enabled with a period of %lld microseconds and a variability of %lld microseconds.\n", sampling_period/1000, sampling_variability/1000);
		}
		else
		{
			mfprintf (stderr, "Extrae: Warning! Value '%s' for <sampling period=\"..\" /> is unrecognized\n", period);
		}
	}

	XML_FREE(period);
	XML_FREE(variability);
	XML_FREE(clocktype);
}
#endif /* SAMPLING_SUPPORT */

/* Configure Callers related parameters */
static void Parse_XML_Callers (int rank, xmlDocPtr xmldoc, xmlNodePtr current_tag)
{
	xmlNodePtr tag;

	UNREFERENCED_PARAMETER(xmldoc);

	/* Parse all TAGs, and annotate them to use them later */
	tag = current_tag->xmlChildrenNode;
	while (tag != NULL)
	{
		/* Skip coments */
		if (!xmlStrcasecmp (tag->name, xmlTEXT) || !xmlStrcasecmp (tag->name, xmlCOMMENT))
		{
		}
		/* Must the tracing facility obtain information about MPI callers? */
		else if (!xmlStrcasecmp (tag->name, TRACE_MPI))
		{
#if defined(MPI_SUPPORT)
			xmlChar *enabled = xmlGetProp_env (rank, tag, TRACE_ENABLED);
			if (enabled != NULL && !xmlStrcasecmp (enabled, xmlYES))
			{
				char *callers = (char*) xmlNodeListGetString_env (rank, xmldoc, tag->xmlChildrenNode, 1);
				if (callers != NULL)
					Parse_Callers (rank, callers, CALLER_MPI);
				XML_FREE(callers);
			}
			XML_FREE(enabled);
#else
			mfprintf (stdout, PACKAGE_NAME": <%s> tag at <Callers> level will be ignored. This library does not support MPI.\n", TRACE_MPI);
#endif
		}
		else if (!xmlStrcasecmp (tag->name, TRACE_SHMEM))
		{
#if defined(OPENSHMEM_SUPPORT)
			xmlChar *enabled = xmlGetProp_env (rank, tag, TRACE_ENABLED);
                        if (enabled != NULL && !xmlStrcasecmp (enabled, xmlYES))
                        {
                                char *callers = (char*) xmlNodeListGetString_env (rank, xmldoc, tag->xmlChildrenNode, 1);
                                if (callers != NULL)
                                        Parse_Callers (rank, callers, CALLER_MPI);
                                XML_FREE(callers);
                        }
                        XML_FREE(enabled);
#else
                        mfprintf (stdout, PACKAGE_NAME": <%s> tag at <Callers> level will be ignored. This library does not support SHMEM.\n", TRACE_SHMEM);
#endif
		}
		else if (!xmlStrcasecmp(tag->name, TRACE_GASPI))
		{
#if defined(GASPI_SUPPORT)
			xmlChar *enabled = xmlGetProp_env(rank, tag, TRACE_ENABLED);
			if (enabled != NULL && !xmlStrcasecmp(enabled, xmlYES))
			{
				char *callers = (char *)xmlNodeListGetString_env(rank, xmldoc, tag->xmlChildrenNode, 1);
				if (callers != NULL)
					Parse_Callers(rank, callers, CALLER_MPI);
				XML_FREE(callers);
			}
			XML_FREE(enabled);
#else
			mfprintf (stdout, PACKAGE_NAME": <%s> tag at <Callers> level will be ignored. This library does not support GASPI.\n", TRACE_GASPI);
#endif
		}
		else if (!xmlStrcasecmp (tag->name, TRACE_DYNAMIC_MEMORY))
		{
#if defined(INSTRUMENT_DYNAMIC_MEMORY)
			xmlChar *enabled = xmlGetProp_env (rank, tag, TRACE_ENABLED);
			if (enabled != NULL && !xmlStrcasecmp (enabled, xmlYES))
			{
				char *callers = (char*) xmlNodeListGetString_env (rank, xmldoc, tag->xmlChildrenNode, 1);
				if (callers != NULL)
					Parse_Callers (rank, callers, CALLER_DYNAMIC_MEMORY);
				XML_FREE(callers);
			}
			XML_FREE(enabled);
#else
			mfprintf (stdout, PACKAGE_NAME": <%s> tag at <Callers> level will be ignored. This library does not support dynamic memory instrumentation.\n", TRACE_DYNAMIC_MEMORY);
#endif
		}
		else if (!xmlStrcasecmp (tag->name, TRACE_IO))
		{
#if defined(INSTRUMENT_IO)
			xmlChar *enabled = xmlGetProp_env (rank, tag, TRACE_ENABLED);
			if (enabled != NULL && !xmlStrcasecmp (enabled, xmlYES))
			{
				char *callers = (char*) xmlNodeListGetString_env (rank, xmldoc, tag->xmlChildrenNode, 1);
				if (callers != NULL)
					Parse_Callers (rank, callers, CALLER_IO);
				XML_FREE(callers);
			}
			XML_FREE(enabled);
#else
			mfprintf (stdout, PACKAGE_NAME": <%s> tag at <Callers> level will be ignored. This library does not support I/O instrumentation.\n", TRACE_IO);
#endif
		}
		else if (!xmlStrcasecmp (tag->name, TRACE_SYSCALL))
		{
#if defined(INSTRUMENT_SYSCALL)
			xmlChar *enabled = xmlGetProp_env (rank, tag, TRACE_ENABLED);
			if (enabled != NULL && !xmlStrcasecmp (enabled, xmlYES))
			{
				char *callers = (char*) xmlNodeListGetString_env (rank, xmldoc, tag->xmlChildrenNode, 1);
				if (callers != NULL)
					Parse_Callers (rank, callers, CALLER_SYSCALL);
				XML_FREE(callers);
			}
			XML_FREE(enabled);
#else
			mfprintf (stdout, PACKAGE_NAME": <%s> tag at <Callers> level will be ignored. This library does not support system calls instrumentation.\n", TRACE_SYSCALL);
#endif
	  }
		/* Must the tracing facility obtain information about callers at sample points? */
		else if (!xmlStrcasecmp (tag->name, TRACE_SAMPLING))
		{
#if defined(SAMPLING_SUPPORT)
			xmlChar *enabled = xmlGetProp_env (rank, tag, TRACE_ENABLED);
			if (enabled != NULL && !xmlStrcasecmp (enabled, xmlYES))
			{
				char *callers = (char*) xmlNodeListGetString_env (rank, xmldoc, tag->xmlChildrenNode, 1);
				if (callers != NULL)
					Parse_Callers (rank, callers, CALLER_SAMPLING);
				XML_FREE(callers);
			}
			XML_FREE(enabled);
#else
			mfprintf (stdout, PACKAGE_NAME": <%s> tag at <Callers> level will be ignored. This library does not support SAMPLING.\n", TRACE_SAMPLING);
#endif
		}
		else
		{
			mfprintf (stderr, PACKAGE_NAME": XML unknown tag '%s' at <callers> level\n", tag->name);
		}

		tag = tag->next;
	}
}

/* Configure Bursts related parameters */
static void Parse_XML_Bursts (int rank, xmlNodePtr current_tag)
{
	xmlChar *threshold = xmlGetProp_env (rank, current_tag, TRACE_THRESHOLD);
	xmlChar *omp_summarization = xmlGetProp_env (rank, current_tag, TRACE_OMP_SUMMARIZATION);

	if(threshold != NULL )
	{
		unsigned long long threshold_value = __Extrae_Utils_getTimeFromStr ((const char*)threshold,
			(const char *)TRACE_THRESHOLD, rank);
		TMODE_setBurstThreshold ( threshold_value );
	}

	if(omp_summarization != NULL )
	{
		TMODE_setBurstOMPSummarization ( !xmlStrcasecmp (omp_summarization, xmlYES) );
	}

	/* Report attributes we do not handle (e.g. the removed mpi-statistics and omp-statistics) */
	for (xmlAttrPtr attr = current_tag->properties; attr != NULL; attr = attr->next)
	{
		if (xmlStrcasecmp (attr->name, TRACE_ENABLED) &&
		    xmlStrcasecmp (attr->name, TRACE_THRESHOLD) &&
		    xmlStrcasecmp (attr->name, TRACE_OMP_SUMMARIZATION))
		{
			mfprintf (stderr, PACKAGE_NAME": XML unknown attribute '%s' at <%s> level\n", attr->name, current_tag->name);
		}
	}

	XML_FREE(threshold);
	XML_FREE(omp_summarization);
}


/* Configure UserFunction related parameters */
static void Parse_XML_UF (int rank, xmlNodePtr current_tag)
{
	xmlNodePtr tag;
	char *list = (char*) xmlGetProp_env (rank, current_tag, TRACE_LIST);
	if (list != NULL)
	{
		InstrumentUFroutines_XL (rank, list);
		InstrumentUFroutines_GCC (rank, list);

		XML_FREE(list);
	}

	/* Parse all TAGs, and annotate them to use them later */
	tag = current_tag->xmlChildrenNode;
	while (tag != NULL)
	{
		/* Skip coments */
		if (!xmlStrcasecmp (tag->name, xmlTEXT) || !xmlStrcasecmp (tag->name, xmlCOMMENT))
		{
		}
		/* Shall we gather counters in the UF calls? */
		else if (!xmlStrcasecmp (tag->name, TRACE_COUNTERS))
		{
			xmlChar *enabled = xmlGetProp_env (rank, tag, TRACE_ENABLED);
			tracejant_hwc_uf = ((enabled != NULL && !xmlStrcasecmp (enabled, xmlYES)));
#if USE_HARDWARE_COUNTERS
			mfprintf (stdout, PACKAGE_NAME": User Function routines will %scollect HW counters information.\n", tracejant_hwc_uf?"":"NOT ");
#else
			mfprintf (stdout, PACKAGE_NAME": <%s> tag at <user-functions> level will be ignored. This library does not support CPU HW.\n", TRACE_COUNTERS);
			tracejant_hwc_uf = FALSE;
#endif
			XML_FREE(enabled);
		}
		else
		{
			mfprintf (stderr, PACKAGE_NAME": XML unknown tag '%s' at <UserFunctions> level\n", tag->name);
		}

		tag = tag->next;
	}
}

#if defined(INSTRUMENT_DYNAMIC_MEMORY)
static void Parse_XML_DynamicMemory (int rank, xmlNodePtr current_tag)
{
	int alloc_enabled = TRUE, free_enabled = FALSE;
	unsigned long long alloc_threshold = 0;

	xmlNodePtr tag = current_tag->xmlChildrenNode;
	while (tag != NULL)
	{
		/* Skip coments */
		if (!xmlStrcasecmp (tag->name, xmlTEXT) || !xmlStrcasecmp (tag->name, xmlCOMMENT))
		{
		}
		/* Should we instrument malloc/realloc calls? with threshold? */
		else if (!xmlStrcasecmp (tag->name, TRACE_DYNAMIC_MEMORY_ALLOC))
		{
			xmlChar *enabled = xmlGetProp_env (rank, tag, TRACE_ENABLED);
			alloc_enabled = ((enabled != NULL && !xmlStrcasecmp (enabled, xmlYES)));
			if (alloc_enabled)
			{
				xmlChar *threshold = xmlGetProp_env (rank, tag, TRACE_DYNAMIC_MEMORY_ALLOC_THRESHOLD);
				alloc_threshold = atoll ((char*)threshold);
				XML_FREE(threshold);
				mfprintf (stdout, PACKAGE_NAME": Dynamic memory allocation routines (malloc/realloc) will be instrumented when they allocate more than %llu bytes.\n", alloc_threshold);
			}
			else
			{
				mfprintf (stdout, PACKAGE_NAME": Dynamic memory allocation routines (malloc/realloc) won't be instrumented.\n");
			}
			XML_FREE(enabled);
		}
		/* Should we instrument free */
		else if (!xmlStrcasecmp (tag->name, TRACE_DYNAMIC_MEMORY_FREE))
		{
			xmlChar *enabled = xmlGetProp_env (rank, tag, TRACE_ENABLED);
			free_enabled = ((enabled != NULL && !xmlStrcasecmp (enabled, xmlYES)));
			mfprintf (stdout, PACKAGE_NAME": Dynamic memory freeing routines (free) will %sbe instrumented.\n", 
			  free_enabled?"":"not ");
			XML_FREE(enabled);
		}
		else
		{
			mfprintf (stderr, PACKAGE_NAME": XML unknown tag '%s' at <UserFunctions> level\n", tag->name);
		}

		tag = tag->next;
	}

	Extrae_set_trace_malloc_allocate (alloc_enabled);
	Extrae_set_trace_malloc_free (free_enabled);
	Extrae_set_trace_malloc_allocate_threshold (alloc_threshold);
}
#endif

#if defined(ENABLE_PEBS_SAMPLING)
/* Configure OpenMP related parameters */
static void Parse_XML_PEBS_Sampling (int rank, xmlDocPtr xmldoc, xmlNodePtr current_tag)
{
	xmlNodePtr tag;
	UNREFERENCED_PARAMETER(xmldoc);

	/* Parse all TAGs, and annotate them to use them later */
	tag = current_tag->xmlChildrenNode;
	while (tag != NULL)
	{
		/* Skip coments */
		if (!xmlStrcasecmp (tag->name, xmlTEXT) || !xmlStrcasecmp (tag->name, xmlCOMMENT))
		{
		}
		/* Is the user passing information related to sampling pebs loads? */
		else if (!xmlStrcasecmp (tag->name, TRACE_PEBS_SAMPLING_LOADS))
		{
			xmlChar *enabled = xmlGetProp_env (rank, tag, TRACE_ENABLED);
			if (enabled != NULL && !xmlStrcasecmp (enabled, xmlYES))
			{
				int min_mem_latency = 3;
				int mem_latency = 0;
				int frequency_default = 100;
				int ifrequency = 0;
				int iperiod = 0;
				int period_default = 1000000;

				Extrae_IntelPEBS_setLoadSampling (TRUE);

				xmlChar *slatency = xmlGetProp_env (rank, tag, TRACE_PEBS_MIN_MEM_LATENCY);
				if (slatency != NULL)
				{
					mem_latency = atoi((char*)slatency);
					if (mem_latency < min_mem_latency)
					{
						mfprintf (stderr, PACKAGE_NAME": Invalid memory latency for tag '%s'. Setting it to %d\n",
						  tag->name, min_mem_latency);
						mem_latency = min_mem_latency;
					}
					Extrae_IntelPEBS_setMinimumLoadLatency (mem_latency);
				}
				else
				{
					mem_latency = min_mem_latency;
					Extrae_IntelPEBS_setMinimumLoadLatency (mem_latency);
				}

				xmlChar *sfrequency = xmlGetProp_env (rank, tag, TRACE_FREQUENCY);
				if (sfrequency != NULL)
				{
					ifrequency = atoi((char*)sfrequency);
					if (ifrequency == 0)
					{
						mfprintf (stderr, PACKAGE_NAME": Invalid frequency for tag '%s'. Setting it to %d\n",
						  tag->name, frequency_default);
						ifrequency = frequency_default;
					}
					Extrae_IntelPEBS_setLoadFrequency (ifrequency);
					mfprintf (stdout, PACKAGE_NAME": Setting up PEBS loads sampling with frequency %d Hz and minimum latency of %d cycles\n",
					  ifrequency, mem_latency);
				}

                                xmlChar *speriod = xmlGetProp_env (rank, tag, TRACE_PERIOD);
                                if (speriod != NULL)
				{
                                        iperiod = atoi((char*)speriod);
	                                if (iperiod == 0)
	                                {
	                                        mfprintf (stderr, PACKAGE_NAME": Invalid period for tag '%s'. Setting it to %d\n",
	                                          tag->name, period_default);
	                                        iperiod = period_default;
	                                }
					Extrae_IntelPEBS_setLoadPeriod (iperiod);
					mfprintf (stdout, PACKAGE_NAME": Setting up PEBS loads sampling with period %d and minimum latency of %d cycles %s\n",
					  iperiod, mem_latency, ((sfrequency != NULL) ? "(overrides frequency setting)" : ""));
				}
				
				if ((sfrequency == NULL) && (speriod == NULL))
				{
					Extrae_IntelPEBS_setLoadPeriod (period_default);
					mfprintf (stdout, PACKAGE_NAME": Setting up PEBS loads sampling with default period %d and minimum latency of %d cycles\n",
                                          period_default, mem_latency);
				}

				XML_FREE (slatency);
				XML_FREE (sfrequency);
				XML_FREE (speriod);
			}
			XML_FREE(enabled);
		}
		/* Is the user passing information related to sampling pebs stores? */
		else if (!xmlStrcasecmp (tag->name, TRACE_PEBS_SAMPLING_STORES))
		{
			xmlChar *enabled = xmlGetProp_env (rank, tag, TRACE_ENABLED);
			if (enabled != NULL && !xmlStrcasecmp (enabled, xmlYES))
			{
				int frequency_default = 100;
				int period_default = 1000000;
				int ifrequency = 0;
				int iperiod = 0;

				Extrae_IntelPEBS_setStoreSampling (TRUE);

				xmlChar *sfrequency = xmlGetProp_env (rank, tag, TRACE_FREQUENCY);
				if (sfrequency != NULL)
				{
					ifrequency = atoi((char*)sfrequency);

					if (ifrequency == 0)
					{
						mfprintf (stderr, PACKAGE_NAME": Invalid frequency for tag '%s'. Setting it to %d\n",
						  tag->name, frequency_default);
						ifrequency = frequency_default;
					}
					Extrae_IntelPEBS_setStoreFrequency (ifrequency);
					mfprintf (stdout, PACKAGE_NAME": Setting up PEBS stores sampling with frequency %d Hz\n",
					  ifrequency);
				}
				
                                xmlChar *speriod = xmlGetProp_env (rank, tag, TRACE_PERIOD);
                                if (speriod != NULL)
                                {
                                        iperiod = atoi((char*)speriod);
                                        if (iperiod == 0)
                                        {
                                                mfprintf (stderr, PACKAGE_NAME": Invalid period for tag '%s'. Setting it to %d\n",
                                                  tag->name, period_default);
                                                iperiod = period_default;
                                        }
                                        Extrae_IntelPEBS_setStorePeriod (iperiod);
                                        mfprintf (stdout, PACKAGE_NAME": Setting up PEBS stores sampling with period %d %s\n",
                                          iperiod, ((sfrequency != NULL) ? "(overrides frequency setting)" : ""));
                                }

				if ((sfrequency == NULL) && (speriod == NULL))
				{
					Extrae_IntelPEBS_setStorePeriod (period_default);
					mfprintf (stdout, PACKAGE_NAME": Setting up PEBS stores sampling with default period %d\n",
                                          period_default);
				}

				XML_FREE (sfrequency);
				XML_FREE (speriod);

				xmlNodePtr subtag;
				subtag = tag->xmlChildrenNode;

				while (subtag != NULL)
				{
					/* Skip coments */
					if (!xmlStrcasecmp (subtag->name, xmlTEXT) || !xmlStrcasecmp (subtag->name, xmlCOMMENT))
					{
					}
					/* Is the user passing information related to sampling pebs loads? */
					else if (!xmlStrcasecmp (subtag->name, TRACE_PEBS_SAMPLING_STORES_OFFCORE_L3Ms))
					{
						xmlChar *offcore_stl3m_enabled = xmlGetProp_env (rank, subtag, TRACE_ENABLED);
						if (offcore_stl3m_enabled != NULL && !xmlStrcasecmp (offcore_stl3m_enabled, xmlYES))
						{
							Extrae_IntelPEBS_setOffcoreStoreL3MSampling(TRUE);
						}
						XML_FREE(offcore_stl3m_enabled);
					}
					subtag = subtag->next;
				}
			}
			XML_FREE(enabled);
		}
		/* Is the user passing information related to sampling pebs on Load L3M? */
		else if (!xmlStrcasecmp (tag->name, TRACE_PEBS_SAMPLING_LOAD_L3Ms))
		{
			xmlChar *enabled = xmlGetProp_env (rank, tag, TRACE_ENABLED);
			if (enabled != NULL && !xmlStrcasecmp (enabled, xmlYES))
			{
				int frequency_default = 100;
				int ifrequency = 0;
				int iperiod = 0;
				int period_default = 1000000;

				Extrae_IntelPEBS_setLoadL3MSampling (TRUE);

				xmlChar *sfrequency = xmlGetProp_env (rank, tag, TRACE_FREQUENCY);
				if (sfrequency != NULL)
				{
					ifrequency = atoi((char*)sfrequency);

					if (ifrequency == 0)
					{
						mfprintf (stderr, PACKAGE_NAME": Invalid frequency for tag '%s'. Setting it to %d\n",
						  tag->name, frequency_default);
						ifrequency = frequency_default;
					}
					Extrae_IntelPEBS_setLoadL3MFrequency (ifrequency);
					mfprintf (stdout, PACKAGE_NAME": Setting up PEBS Load L3 misses sampling with frequency %d Hz\n",
					  ifrequency);
				}

                                xmlChar *speriod = xmlGetProp_env (rank, tag, TRACE_PERIOD);
                                if (speriod != NULL)
                                {
                                        iperiod = atoi((char*)speriod);
                                        if (iperiod == 0)
                                        {
                                                mfprintf (stderr, PACKAGE_NAME": Invalid period for tag '%s'. Setting it to %d\n",
                                                  tag->name, period_default);
                                                iperiod = period_default;
                                        }
                                        Extrae_IntelPEBS_setLoadL3MPeriod (iperiod);
                                        mfprintf (stdout, PACKAGE_NAME": Setting up PEBS Load L3 misses sampling with period %d %s\n",
                                          iperiod, ((sfrequency != NULL) ? "(overrides frequency setting)" : ""));
                                }

				if ((sfrequency == NULL) && (speriod == NULL))
				{
					Extrae_IntelPEBS_setLoadL3MPeriod (period_default);
					mfprintf (stdout, PACKAGE_NAME": Setting up PEBS Load L3 misses sampling with default period %d\n",
                                          period_default);
				}

				XML_FREE (sfrequency);
				XML_FREE (speriod);
			}
			XML_FREE(enabled);
		}
		else
		{
			mfprintf (stderr, PACKAGE_NAME": XML unknown tag '%s' at <%s> level\n", tag->name, TRACE_PEBS_SAMPLING);
		}

		tag = tag->next;
	}
}
#endif

#if defined(OMP_SUPPORT) || defined(SMPSS_SUPPORT)
/* Configure OpenMP related parameters */
static void Parse_XML_OMP (int rank, xmlDocPtr xmldoc, xmlNodePtr current_tag)
{
	xmlNodePtr tag;

	/* Parse all TAGs, and annotate them to use them later */
	tag = current_tag->xmlChildrenNode;
	while (tag != NULL)
	{
		/* Skip coments */
		if (!xmlStrcasecmp (tag->name, xmlTEXT) || !xmlStrcasecmp (tag->name, xmlCOMMENT))
		{
		}
		/* Shall we instrument openmp lock routines? */
		else if (!xmlStrcasecmp (tag->name, TRACE_OMP_LOCKS))
		{
#if defined(OMP_SUPPORT)
			xmlChar *enabled = xmlGetProp_env (rank, tag, TRACE_ENABLED);
			setTrace_OMPLocks ((enabled != NULL && !xmlStrcasecmp (enabled, xmlYES)));
			XML_FREE(enabled);
#endif
		}
		/* Shall we instrument openmp taskloop? */
		else if (!xmlStrcasecmp (tag->name, TRACE_OMP_TASKLOOP))
		{
#if defined(OMP_SUPPORT)
			xmlChar *enabled = xmlGetProp_env (rank, tag, TRACE_ENABLED);
			setTrace_OpenMP_Taskloop ((enabled != NULL && !xmlStrcasecmp (enabled, xmlYES)));
			XML_FREE(enabled);
#endif
		}
		/* Shall we gather counters in the OMP calls? */
		else if (!xmlStrcasecmp (tag->name, TRACE_COUNTERS))
		{
			xmlChar *enabled = xmlGetProp_env (rank, tag, TRACE_ENABLED);
			tracejant_hwc_omp = ((enabled != NULL && !xmlStrcasecmp (enabled, xmlYES)));
#if USE_HARDWARE_COUNTERS
			mfprintf (stdout, PACKAGE_NAME": OpenMP routines will %scollect HW counters information.\n", tracejant_hwc_omp?"":"NOT ");
#else
			mfprintf (stdout, PACKAGE_NAME": <%s> tag at <OpenMP> level will be ignored. This library does not support CPU HW.\n", TRACE_COUNTERS);
			tracejant_hwc_omp = FALSE;
#endif
			XML_FREE(enabled);
		}
		/* Which OpenMP statistics shall be reported? */
		else if (!xmlStrcasecmp (tag->name, TRACE_RUNTIME_STATISTICS))
		{
			Parse_XML_RuntimeStatistics (rank, xmldoc, tag, OMP_STATS_GROUP);
		}
		else
		{
			mfprintf (stderr, PACKAGE_NAME": XML unknown tag '%s' at <OpenMP> level\n", tag->name);
		}

		tag = tag->next;
	}
}
#endif

#if defined(NEW_OMP_SUPPORT)
/* Configure OpenMP related parameters */
static void Parse_XML_OMP (int rank, xmlDocPtr xmldoc, xmlNodePtr current_tag)
{
	xmlNodePtr tag;

	/* Parse all TAGs, and annotate them to use them later */
	tag = current_tag->xmlChildrenNode;
	while (tag != NULL)
	{
		/* Skip coments */
		if (!xmlStrcasecmp (tag->name, xmlTEXT) || !xmlStrcasecmp (tag->name, xmlCOMMENT))
		{
		}
		/* Shall we instrument openmp lock routines? */
		else if (!xmlStrcasecmp (tag->name, TRACE_OMP_LOCKS))
		{
			xmlChar *enabled = xmlGetProp_env (rank, tag, TRACE_ENABLED);
			if (enabled != NULL && !xmlStrcasecmp (enabled, xmlYES)) 
				xtr_OMP_config_enable(OMP_LOCKS_ENABLED);
			XML_FREE(enabled);
		}
		/* Shall we instrument openmp task's dependencies? */
		else if (!xmlStrcasecmp (tag->name, TRACE_OMP_TASK))
		{
			xmlChar *task_deps = xmlGetProp_env (rank, tag, TRACE_OMP_TASK_DEPS);
			if (task_deps != NULL && !xmlStrcasecmp (task_deps, xmlYES)) 
				xtr_OMP_config_enable(OMP_TASK_DEPENDENCY_LINE_ENABLED);
			XML_FREE(task_deps);
		}
		/* Shall we instrument openmp taskloop? */
		else if (!xmlStrcasecmp (tag->name, TRACE_OMP_TASKLOOP))
		{
			xmlChar *enabled = xmlGetProp_env (rank, tag, TRACE_ENABLED);
			if (enabled != NULL && !xmlStrcasecmp (enabled, xmlYES)) 
				xtr_OMP_config_enable(OMP_TASKLOOP_ENABLED);

			xmlChar *taskloop_deps = xmlGetProp_env (rank, tag, TRACE_OMP_TASK_DEPS);
			if (taskloop_deps != NULL && !xmlStrcasecmp (taskloop_deps, xmlYES)) 
				xtr_OMP_config_enable(OMP_TASKLOOP_DEPENDENCY_LINE_ENABLED);

			XML_FREE(enabled);
			XML_FREE(taskloop_deps);
		}
		/* Shall we gather counters in the OMP calls? */
		else if (!xmlStrcasecmp (tag->name, TRACE_COUNTERS))
		{
			xmlChar *enabled = xmlGetProp_env (rank, tag, TRACE_ENABLED);
			if (enabled != NULL && !xmlStrcasecmp (enabled, xmlYES)) 
				xtr_OMP_config_enable(OMP_COUNTERS_ENABLED);
#if USE_HARDWARE_COUNTERS
			mfprintf (stdout, PACKAGE_NAME": OpenMP routines will %scollect HW counters information.\n", tracejant_hwc_omp?"":"NOT ");
#else
			mfprintf (stdout, PACKAGE_NAME": <%s> tag at <OpenMP> level will be ignored. This library does not support CPU HW.\n", TRACE_COUNTERS);
			tracejant_hwc_omp = FALSE;
#endif
			XML_FREE(enabled);
		}
		/* Which OpenMP statistics shall be reported? */
		else if (!xmlStrcasecmp (tag->name, TRACE_RUNTIME_STATISTICS))
		{
			Parse_XML_RuntimeStatistics (rank, xmldoc, tag, OMP_STATS_GROUP);
		}
		else
		{
			mfprintf (stderr, PACKAGE_NAME": XML unknown tag '%s' at <OpenMP> level\n", tag->name);
		}

		tag = tag->next;
	}
}
#endif


#if defined(PTHREAD_SUPPORT)
/* Configure OpenMP related parameters */
static void Parse_XML_PTHREAD (int rank, xmlDocPtr xmldoc, xmlNodePtr current_tag)
{
	xmlNodePtr tag;
	UNREFERENCED_PARAMETER(xmldoc);

	/* Parse all TAGs, and annotate them to use them later */
	tag = current_tag->xmlChildrenNode;
	while (tag != NULL)
	{
		/* Skip coments */
		if (!xmlStrcasecmp (tag->name, xmlTEXT) || !xmlStrcasecmp (tag->name, xmlCOMMENT))
		{
		}
		/* Shall we instrument openmp lock routines? */
		else if (!xmlStrcasecmp (tag->name, TRACE_PTHREAD_LOCKS))
		{
			xmlChar *enabled = xmlGetProp_env (rank, tag, TRACE_ENABLED);
			Extrae_pthread_instrument_locks ((enabled != NULL && !xmlStrcasecmp (enabled, xmlYES)));
			XML_FREE(enabled);
		}
		/* Shall we gather counters in the UF calls? */
		else if (!xmlStrcasecmp (tag->name, TRACE_COUNTERS))
		{
			xmlChar *enabled = xmlGetProp_env (rank, tag, TRACE_ENABLED);
			Extrae_set_pthread_hwc_tracing (
			  (enabled != NULL && !xmlStrcasecmp (enabled, xmlYES)));
#if USE_HARDWARE_COUNTERS
			mfprintf (stdout, PACKAGE_NAME": pthread routines will %scollect HW counters information.\n", Extrae_get_pthread_hwc_tracing()?"":"NOT ");
#else
			mfprintf (stdout, PACKAGE_NAME": <%s> tag at <pthread> level will be ignored. This library does not support CPU HW.\n", TRACE_COUNTERS);
			Extrae_set_pthread_hwc_tracing (FALSE);
#endif
			XML_FREE(enabled);
		}
		else
		{
			mfprintf (stderr, PACKAGE_NAME": XML unknown tag '%s' at <pthread> level\n", tag->name);
		}

		tag = tag->next;
	}
}
#endif

#if defined(CUDA_SUPPORT)
/* Configure CUDA related parameters */
static void Parse_XML_CUDA(int rank, xmlNodePtr current_tag)
{
	xmlNodePtr tag;

	xmlChar* maxCudaEvStr = xmlGetProp_env(rank, current_tag, TRACE_CUDA_EVENTS_BUFFER_SIZE);
	if (maxCudaEvStr != NULL)
	{
		unsigned cu_events_block_size = atoi((char*)maxCudaEvStr);
		if(cu_events_block_size > 0)
			XTR_GPU_SET_EVENTS_BLOCK_SIZE(cu_events_block_size);
		mfprintf (stdout, PACKAGE_NAME": Number of allocated CUDA events per block is %u \n", XTR_GPU_EVENTS_BLOCK_SIZE);
	}
}
#endif

#if defined(HIP_SUPPORT)
/* Configure HIP related parameters */
static void Parse_XML_HIP(int rank, xmlNodePtr current_tag)
{
	xmlNodePtr tag;

	xmlChar* maxHipEvStr = xmlGetProp_env(rank, current_tag, TRACE_HIP_EVENTS_BUFFER_SIZE);
	if (maxHipEvStr != NULL)
	{
		unsigned hi_events_block_size = atoi((char*)maxHipEvStr);
		if(hi_events_block_size > 0)
			XTR_GPU_SET_EVENTS_BLOCK_SIZE(hi_events_block_size);
		mfprintf (stdout, PACKAGE_NAME": Number of allocated HIP events per block is %u \n", XTR_GPU_EVENTS_BLOCK_SIZE);
	}
}
#endif

/* Configure storage related parameters */
static void Parse_XML_Storage (int rank, xmlDocPtr xmldoc, xmlNodePtr current_tag)
{
	xmlNodePtr tag;

	/* Parse all TAGs, and annotate them to use them later */
	tag = current_tag->xmlChildrenNode;
	while (tag != NULL)
	{
		/* Skip coments */
		if (!xmlStrcasecmp (tag->name, xmlTEXT) || !xmlStrcasecmp (tag->name, xmlCOMMENT))
		{
		}
		/* Does the user want to change the file size? */
		else if (!xmlStrcasecmp (tag->name, TRACE_SIZE))
		{
			xmlChar *enabled = xmlGetProp_env (rank, tag, TRACE_ENABLED);
			if (enabled != NULL && !xmlStrcasecmp (enabled, xmlYES))
			{
				char *fsize = (char*) xmlNodeListGetString_env (rank, xmldoc, tag->xmlChildrenNode, 1);
				if (fsize != NULL)
				{
					file_size = atoi((char*)fsize);
					if (file_size <= 0)
					{
						mfprintf (stderr, PACKAGE_NAME": Invalid file size value.\n");
					}
					else if (file_size > 0)
					{
						mfprintf (stdout, PACKAGE_NAME": Intermediate file size set to %d Mbytes.\n", file_size);
					}
				}
				XML_FREE(fsize);
			}
			XML_FREE(enabled);
		}
		/* Where must we store the intermediate files? DON'T FREE it's used below */
		else if (!xmlStrcasecmp (tag->name, TRACE_DIR))
		{
			xmlChar *enabled = xmlGetProp_env (rank, tag, TRACE_ENABLED);
			if (enabled != NULL && !xmlStrcasecmp (enabled, xmlYES))
				temporal_d = (char*) xmlNodeListGetString_env (rank, xmldoc, tag->xmlChildrenNode, 1);
			XML_FREE(enabled);
		}
		/* Where must we store the final intermediate files?  DON'T FREE it's used below */
		else if (!xmlStrcasecmp (tag->name, TRACE_FINAL_DIR))
		{
			xmlChar *enabled = xmlGetProp_env (rank, tag, TRACE_ENABLED);
			if (enabled != NULL && !xmlStrcasecmp (enabled, xmlYES))
				final_d = (char*) xmlNodeListGetString_env (rank, xmldoc, tag->xmlChildrenNode, 1);
			XML_FREE(enabled);
		}
		/* Obtain the MPIT prefix */
		else if (!xmlStrcasecmp (tag->name, TRACE_PREFIX))
		{
			xmlChar *enabled = xmlGetProp_env (rank, tag, TRACE_ENABLED);
			if (enabled != NULL && !xmlStrcasecmp (enabled, xmlYES))
			{
				char *p_name = (char*) xmlNodeListGetString_env (rank, xmldoc, tag->xmlChildrenNode, 1);
				strncpy (PROGRAM_NAME, p_name, sizeof(PROGRAM_NAME));
				TracePrefixFound = TRUE;
				XML_FREE(p_name);
			}
			else
			{
				/* If not enabled, just put TRACE as the program name */
				strncpy (PROGRAM_NAME, "TRACE", strlen("TRACE")+1);
				TracePrefixFound = TRUE;
			}
			XML_FREE(enabled);
		}
		else
		{
			mfprintf (stderr, PACKAGE_NAME": XML unknown tag '%s' at <Storage> level\n", tag->name);
		}

		tag = tag->next;
	}
}

/* Configure buffering related parameters */
static void Parse_XML_Buffer (int rank, xmlDocPtr xmldoc, xmlNodePtr current_tag)
{
	xmlNodePtr tag;

	/* Parse all TAGs, and annotate them to use them later */
	tag = current_tag->xmlChildrenNode;
	while (tag != NULL)
	{
		/* Skip coments */
		if (!xmlStrcasecmp (tag->name, xmlTEXT) || !xmlStrcasecmp (tag->name, xmlCOMMENT))
		{
		}
		/* Must we limit the buffer size? */
		else if (!xmlStrcasecmp (tag->name, TRACE_SIZE))
		{
			xmlChar *enabled = xmlGetProp_env (rank, tag, TRACE_ENABLED);
			if (enabled != NULL && !xmlStrcasecmp (enabled, xmlYES))
			{
				char *bsize = (char*) xmlNodeListGetString_env (rank, xmldoc, tag->xmlChildrenNode, 1);
				if (bsize != NULL)
				{
					int size = atoi((char*)bsize);
					buffer_size = (size<=0)?EVT_NUM:size;
					mfprintf (stdout, PACKAGE_NAME": Tracing buffer can hold %d events\n", buffer_size);
				}
				XML_FREE(bsize);
			}
			XML_FREE(enabled);
		}
		/* Do we activate the circular buffering ? */
		else if (!xmlStrcasecmp (tag->name, TRACE_CIRCULAR))
		{
			xmlChar *enabled = xmlGetProp_env (rank, tag, TRACE_ENABLED);
			if (enabled != NULL && !xmlStrcasecmp (enabled, xmlYES))
			{
				circular_buffering = 1;
			}
			mfprintf (stdout, PACKAGE_NAME": Circular buffer %s.\n", circular_buffering?"enabled":"disabled");
			XML_FREE(enabled);
		}
		else
		{
			mfprintf (stderr, PACKAGE_NAME": XML unknown tag '%s' at <Buffer> level\n", tag->name);
		}

		tag = tag->next;
	}
}

#if USE_HARDWARE_COUNTERS
static void Parse_XML_Counters_CPU_Sampling (int rank, xmlDocPtr xmldoc, xmlNodePtr current, int *num, char ***counters, unsigned long long **periods)
{
	xmlNodePtr set_tag;
	xmlChar *enabled;
	int num_sampling_hwc, i;
	unsigned long long *t_periods = NULL;
	char **t_counters = NULL;

	/* HSG ATTENTION!
	   Originally, the XML tag for period was 'frequency!". For now, we check for
	   both period (first) and frequency (second), just to be compatible with old
	   XMLs!
	*/

	/* Parse all HWC sets, and annotate them to use them later */
	set_tag = current->xmlChildrenNode;
	num_sampling_hwc = 0;
	while (set_tag != NULL)
	{
		/* Skip coments */
		if (!xmlStrcasecmp (set_tag->name, xmlTEXT) || !xmlStrcasecmp (set_tag->name, xmlCOMMENT))
		{
		}
		else if (!xmlStrcasecmp (set_tag->name, TRACE_SAMPLING))
		{
			enabled = xmlGetProp_env (rank, set_tag, TRACE_ENABLED);
			if (enabled != NULL && !xmlStrcasecmp (enabled, xmlYES))
			{
				char *tmp = (char*) xmlGetProp_env (rank, set_tag, TRACE_PERIOD);
				if (tmp == NULL)
					tmp = (char*) xmlGetProp_env (rank, set_tag, TRACE_FREQUENCY);

				if (atoll ((char*)tmp) > 0)
					num_sampling_hwc++;
			}
			XML_FREE(enabled);
		}
		set_tag = set_tag->next;
	}

	if (num_sampling_hwc > 0)
	{
		t_counters = (char **) xmalloc (sizeof(char*) * num_sampling_hwc);
		t_periods = (unsigned long long *) xmalloc (sizeof(unsigned long long) * num_sampling_hwc);
		
		/* Parse all HWC sets, and annotate them to use them later */
		set_tag = current->xmlChildrenNode;
		i = 0;
		while (set_tag != NULL && i < num_sampling_hwc)
		{
			/* Skip coments */
			if (!xmlStrcasecmp (set_tag->name, xmlTEXT) || !xmlStrcasecmp (set_tag->name, xmlCOMMENT))
			{
			}
			else if (!xmlStrcasecmp (set_tag->name, TRACE_SAMPLING))
			{
				enabled = xmlGetProp_env (rank, set_tag, TRACE_ENABLED);
				if (enabled != NULL && !xmlStrcasecmp (enabled, xmlYES))
				{
					char *tmp = (char*) xmlGetProp_env (rank, set_tag, TRACE_PERIOD);
					if (tmp == NULL)
						tmp = (char*) xmlGetProp_env (rank, set_tag, TRACE_FREQUENCY);

					t_counters[i] = (char*) xmlNodeListGetString_env (rank, xmldoc, set_tag->xmlChildrenNode, 1);
					t_periods[i] = __Extrae_Utils_getFactorValue (tmp, "XML:: sampling <period property> (or <frequency>)", rank);

					if (t_periods[i] <= 0)
					{
						mfprintf (stderr, PACKAGE_NAME": Error invalid sampling period for counter %s\n", t_counters[i]);
					}
					else
						i++;
				}
				XML_FREE(enabled);
			}
			set_tag = set_tag->next;
		}
	}
	
	*num = num_sampling_hwc;
	*periods = t_periods;
	*counters = t_counters;
}

/* Configure CPU HWC information */
static void Parse_XML_Counters_CPU (int rank, xmlDocPtr xmldoc, xmlNodePtr current)
{
	xmlNodePtr set_tag;
	char **setofcounters;
	xmlChar *enabled;
	int numofcounters;
	int numofsets = 0;
	int i;

	/* Parse all HWC sets, and annotate them to use them later */
	set_tag = current->xmlChildrenNode;
	while (set_tag != NULL)
	{
		/* Skip coments */
		if (!xmlStrcasecmp (set_tag->name, xmlTEXT) || !xmlStrcasecmp (set_tag->name, xmlCOMMENT))
		{
		}
		else if (!xmlStrcasecmp (set_tag->name, TRACE_HWCSET))
		{
			/* This 'numofsets' is the pretended number of set in the XML line. 
			It will help debugging the XML when multiple sets are defined */
			numofsets++;

			enabled = xmlGetProp_env (rank, set_tag, TRACE_ENABLED);
			if (enabled != NULL && !xmlStrcasecmp (enabled, xmlYES))
			{
				int OvfNum;
				char **OvfCounters;
				unsigned long long *OvfPeriods;

				char *counters, *domain, *changeat_glops, *changeat_time;
				
				counters = (char*) xmlNodeListGetString_env (rank, xmldoc, set_tag->xmlChildrenNode, 1);
				domain = (char*) xmlGetProp_env (rank, set_tag, TRACE_HWCSET_DOMAIN);
				changeat_glops = (char*) xmlGetProp_env (rank, set_tag, TRACE_HWCSET_CHANGEAT_GLOBALOPS);
				changeat_time = (char*) xmlGetProp_env (rank, set_tag, TRACE_HWCSET_CHANGEAT_TIME);

				numofcounters = __Extrae_Utils_explode (counters, ",", &setofcounters);

				Parse_XML_Counters_CPU_Sampling (rank, xmldoc, set_tag, &OvfNum, &OvfCounters, &OvfPeriods);

				HWC_Add_Set (numofsets, rank, numofcounters, setofcounters, domain, changeat_glops, changeat_time, OvfNum, OvfCounters, OvfPeriods);

				for (i = 0; i < numofcounters; i++)
					xfree (setofcounters[i]);

				XML_FREE(counters);
				XML_FREE(changeat_glops);
				XML_FREE(changeat_time);
				XML_FREE(domain);
			}
			XML_FREE(enabled);
		}
		set_tag = set_tag->next;
	}
}
#endif /* USE_HARDWARE_COUNTERS */

/* Configure Counters related parameters */
static void Parse_XML_Counters (int rank, int world_size, xmlDocPtr xmldoc, xmlNodePtr current_tag)
{
	xmlNodePtr tag;

	UNREFERENCED_PARAMETER(xmldoc);
#if !USE_HARDWARE_COUNTERS
	UNREFERENCED_PARAMETER(world_size);
#endif

	/* Parse all TAGs, and annotate them to use them later */
	tag = current_tag->xmlChildrenNode;
	while (tag != NULL)
	{
		/* Here we will check all the options for <counters tag>. Nowadays the only
		   available subtag is <cpu> which depends on the availability of PAPI. */
		/* Skip coments */
		if (!xmlStrcasecmp (tag->name, xmlTEXT) || !xmlStrcasecmp (tag->name, xmlCOMMENT))
		{
		}
		/* Check if the HWC are being configured at the XML. If so, init them
	   and gather all the sets so as to usem them later. */
		else if (!xmlStrcasecmp (tag->name, TRACE_CPU))
		{
			xmlChar *hwc_enabled = xmlGetProp_env (rank, tag, TRACE_ENABLED);
			char *hwc_startset = (char*) xmlGetProp_env (rank, tag, TRACE_STARTSET);
			if (hwc_enabled != NULL && !xmlStrcasecmp(hwc_enabled, xmlYES))
			{
#if USE_HARDWARE_COUNTERS
				unsigned topdown_level = TOPDOWN_DISABLED;
				xmlChar *hwc_topdown = xmlGetProp_env (rank, tag, TRACE_TOPDOWN);

				if (hwc_topdown != NULL)
				{
					int topdown_value = atoi ((char *)hwc_topdown);

					if (topdown_value == TOPDOWN_LEVEL_1 || topdown_value == TOPDOWN_LEVEL_2)
						topdown_level = (unsigned)topdown_value;
					else
						mfprintf (stderr, PACKAGE_NAME": invalid topdown=\"%s\" (allowed 1|2) in <%s>\n",
							hwc_topdown, TRACE_CPU);
					XML_FREE(hwc_topdown);
				}
				HWC_Initialize (0);

				Parse_XML_Counters_CPU (rank, xmldoc, tag);
				if (hwc_startset != NULL)
					HWC_Parse_XML_Config (rank, world_size, hwc_startset);

				if (topdown_level != TOPDOWN_DISABLED)
					EnableTopDownCounters (topdown_level, rank);
#else
				mfprintf (stdout, PACKAGE_NAME": <%s> tag at <%s> level will be ignored. This library does not support CPU HW.\n", TRACE_CPU, TRACE_COUNTERS);
#endif
			}
			XML_FREE(hwc_startset);
			XML_FREE(hwc_enabled);
		}
		else if (!xmlStrcasecmp (tag->name, TRACE_UNCORE))
		{
			/* Read by extrae-uncore, and by the MPI tracing library to start the readers */
			xmlChar *enabled = xmlGetProp_env (rank, tag, TRACE_ENABLED);
			xmlChar *counters = xmlNodeListGetString_env (rank, xmldoc, tag->xmlChildrenNode, 1);
			Extrae_set_UncoreRequested (enabled != NULL && !xmlStrcasecmp (enabled, xmlYES) &&
			  counters != NULL && xmlStrlen (counters) > 0);
			XML_FREE(counters);
			XML_FREE(enabled);
		}
		else if (!xmlStrcasecmp (tag->name, TRACE_NETWORK))
		{
#if defined(TEMPORARILY_DISABLED)
			xmlChar *enabled = xmlGetProp_env (rank, tag, TRACE_ENABLED);
			tracejant_network_hwc = (enabled != NULL && !xmlStrcasecmp (enabled, xmlYES));
			mfprintf (stdout, PACKAGE_NAME": Network counters are %s.\n", tracejant_network_hwc?"enabled":"disabled");
			XML_FREE(enabled);
#endif
		}
		else if (!xmlStrcasecmp (tag->name, TRACE_RUSAGE))
		{
			xmlChar *enabled = xmlGetProp_env (rank, tag, TRACE_ENABLED);
			tracejant_rusage = (enabled != NULL && !xmlStrcasecmp (enabled, xmlYES));
			mfprintf (stdout, PACKAGE_NAME": Resource usage is %s at flush buffer.\n", tracejant_rusage?"enabled":"disabled");
			XML_FREE(enabled);
		}
		else if (!xmlStrcasecmp (tag->name, TRACE_MEMUSAGE))
		{
			xmlChar *enabled = xmlGetProp_env (rank, tag, TRACE_ENABLED);
			tracejant_memusage = (enabled != NULL && !xmlStrcasecmp (enabled, xmlYES));
			mfprintf (stdout, PACKAGE_NAME": Memory usage is %s at flush buffer.\n", tracejant_memusage?"enabled":"disabled");
			XML_FREE(enabled);
		}
		else
		{
			mfprintf (stderr, PACKAGE_NAME": XML unknown tag '%s' at <Counters> level\n", tag->name);
		}

		tag = tag->next;
	}
}


/* Configure <remote-control> related parameters */
static void Parse_XML_RemoteControl (int rank, xmlDocPtr xmldoc, xmlNodePtr current_tag)
{
  xmlNodePtr tag;
  int ActiveRemoteControls = 0;

  /* Parse all TAGs, and annotate them to use them later */
  tag = current_tag->xmlChildrenNode;
  while (tag != NULL)
  {
    if (!xmlStrcasecmp (tag->name, xmlTEXT) || !xmlStrcasecmp (tag->name, xmlCOMMENT)) { /* Skip comments */ }

    else if (!xmlStrcasecmp (tag->name, REMOTE_CONTROL_METHOD_ONLINE))
    {
      xmlChar *enabled = xmlGetProp_env (rank, tag, TRACE_ENABLED);
      if (enabled != NULL && !xmlStrcasecmp (enabled, xmlYES))
      {
#if defined(HAVE_ONLINE)
        ActiveRemoteControls++;

        /* Enable the on-line analysis */
        Online_Enable();

        /* Parse the on-line analysis configuration */
        Parse_XML_Online(rank, xmldoc, tag);
#else
		UNREFERENCED_PARAMETER(xmldoc);
        mfprintf(stdout, PACKAGE_NAME": XML Warning: Remote control mechanism set to \"On-line analysis\" but this library does not support it! Setting will be ignored...\n");
#endif
      }
      XML_FREE(enabled);
    }
    tag = tag->next;
  }
  if (ActiveRemoteControls > 1)
  {
    mfprintf (stderr, PACKAGE_NAME": XML error: Only 1 remote control mechanism can be activated at <%s>\n", TRACE_REMOTE_CONTROL);
    exit(-1);
  }
}

/* Configure <others> related parameters */
static void Parse_XML_TraceControl (int rank, int world_size, xmlDocPtr xmldoc, xmlNodePtr current_tag)
{
	xmlNodePtr tag;

	UNREFERENCED_PARAMETER(world_size);

	/* Parse all TAGs, and annotate them to use them later */
	tag = current_tag->xmlChildrenNode;
	while (tag != NULL)
	{
		if (!xmlStrcasecmp (tag->name, xmlTEXT) || !xmlStrcasecmp (tag->name, xmlCOMMENT)) { /* Skip comments */ }

		/* Must we check for a control file? */
		else if (!xmlStrcasecmp (tag->name, TRACE_CONTROL_FILE))
		{
			xmlChar *enabled = xmlGetProp_env (rank, tag, TRACE_ENABLED);
			if (enabled != NULL && !xmlStrcasecmp (enabled, xmlYES))
			{
				char *c_file = (char*) xmlNodeListGetString_env (rank, xmldoc, tag->xmlChildrenNode, 1);
				if (c_file != NULL)
				{
					char *tmp;

					Extrae_setCheckControlFile (TRUE);
					Extrae_setCheckControlFileName (c_file);

					mfprintf (stdout, PACKAGE_NAME": Control file is '%s'. Tracing will be disabled until the file exists.\n", c_file);

					/* Let the user tune how often will be checked the existence of the control file */
					tmp = (char*) xmlGetProp_env (rank, tag, TRACE_FREQUENCY);
					if (tmp != NULL)
					{
						WantedCheckControlPeriod = __Extrae_Utils_getTimeFromStr ((const char*) tmp,
						  (const char*) TRACE_FREQUENCY,
						  rank);
						if (WantedCheckControlPeriod >= 1000000000)
						{
							mfprintf (stdout, PACKAGE_NAME": Control file will be checked every %llu seconds\n", WantedCheckControlPeriod / 1000000000);
						}
						else if (WantedCheckControlPeriod < 1000000000 && WantedCheckControlPeriod > 0)
						{
							mfprintf (stdout, PACKAGE_NAME": Control file will be checked every %llu nanoseconds\n", WantedCheckControlPeriod);
						}
					}
					XML_FREE(tmp);
				}
				XML_FREE(c_file);
			}
			XML_FREE(enabled);
		}
		/* Must we check for global-ops counters? */
		else if (!xmlStrcasecmp (tag->name, TRACE_CONTROL_GLOPS))
		{
			xmlChar *enabled = xmlGetProp_env (rank, tag, TRACE_ENABLED);
			if (enabled != NULL && !xmlStrcasecmp (enabled, xmlYES))
			{
#if defined(MPI_SUPPORT)
				char *trace_intervals = (char*) xmlNodeListGetString_env (rank, xmldoc, tag->xmlChildrenNode, 1);
				if (trace_intervals != NULL)
				{
					Extrae_setCheckForGlobalOpsTracingIntervals (TRUE);
					Parse_GlobalOps_Tracing_Intervals (trace_intervals);
					XML_FREE(trace_intervals);
				}
#else
				mfprintf (stdout, PACKAGE_NAME": Warning! <%s> tag will be ignored. This library does not support MPI.\n", TRACE_CONTROL_GLOPS);
#endif
			}
			XML_FREE(enabled);
		}

		else if (!xmlStrcasecmp (tag->name, TRACE_REMOTE_CONTROL))
		{
			xmlChar *enabled = xmlGetProp_env (rank, tag, TRACE_ENABLED);
			if (enabled != NULL && !xmlStrcasecmp (enabled, xmlYES))
			{
				Parse_XML_RemoteControl (rank, xmldoc, tag);
			}
			XML_FREE(enabled);
		}

		else
		{
			mfprintf (stderr, PACKAGE_NAME": XML unknown tag '%s' at <%s> level\n", tag->name, TRACE_CONTROL);
		}

		tag = tag->next;
	}
}

#if defined(EMBED_MERGE_IN_TRACE)

#include "options.h" /* for merger options */

/* Configure <merge> related parameters */
static void Parse_XML_Merge (int rank, xmlDocPtr xmldoc, xmlNodePtr current_tag,
	xmlChar *tracetype)
{
	xmlChar *synchronization;
	xmlChar *binary;
#if defined(MPI_SUPPORT)
	xmlChar *treefanout;
#endif
	xmlChar *maxmemory;
	xmlChar *jointstates;
	xmlChar *sortaddresses;
	xmlChar *keepmpits;
	xmlChar *traceoverwrite;
	xmlChar *stopatpct_s;
	long     stopatpct = 0;
	xmlChar *translate_addresses;
	xmlChar *translate_data_addresses;
	xmlChar *sort_trace;
	char *filename;

	if (tracetype != NULL && !xmlStrcasecmp (tracetype, TRACE_TYPE_DIMEMAS))
		set_option_merge_ParaverFormat (FALSE);
	else
		set_option_merge_ParaverFormat (TRUE);

	keepmpits = xmlGetProp_env (rank, current_tag, TRACE_MERGE_KEEP_MPITS);
	if (keepmpits != NULL)
		set_option_merge_RemoveFiles (!(!xmlStrcasecmp (keepmpits, xmlYES)));
	else
		set_option_merge_RemoveFiles (FALSE);

	traceoverwrite = xmlGetProp_env (rank, current_tag, TRACE_MERGE_OVERWRITE);
	if (traceoverwrite != NULL)
		set_option_merge_TraceOverwrite (!xmlStrcasecmp (traceoverwrite, xmlYES));
	else
		set_option_merge_TraceOverwrite (TRUE);

	synchronization = xmlGetProp_env (rank, current_tag, TRACE_MERGE_SYNCHRONIZATION);
	if (synchronization != NULL && !xmlStrcasecmp (synchronization, TRACE_MERGE_SYN_DEFAULT))
	{
		set_option_merge_SincronitzaTasks (TRUE);
		set_option_merge_SincronitzaTasks_byNode (TRUE);
	}
	else if (synchronization != NULL && !xmlStrcasecmp (synchronization, TRACE_MERGE_SYN_NODE))
	{
		set_option_merge_SincronitzaTasks (TRUE);
		set_option_merge_SincronitzaTasks_byNode (TRUE);
	}
	else if (synchronization != NULL && !xmlStrcasecmp (synchronization, TRACE_MERGE_SYN_TASK))
	{
		set_option_merge_SincronitzaTasks (TRUE);
		set_option_merge_SincronitzaTasks_byNode (FALSE);
	}
	else if (synchronization != NULL && !xmlStrcasecmp (synchronization, xmlNO))
	{
		set_option_merge_SincronitzaTasks (FALSE);
		set_option_merge_SincronitzaTasks_byNode (FALSE);
	}

	maxmemory = xmlGetProp_env (rank, current_tag, TRACE_MERGE_MAX_MEMORY);
	if (maxmemory != NULL)
	{
		if (atoi((char*)maxmemory) <= 0)
		{
			mfprintf (stderr, PACKAGE_NAME": Warning! Invalid value '%s' for property <%s> in tag <%s>. Setting to 512Mbytes.\n",
				maxmemory, TRACE_MERGE, TRACE_MERGE_MAX_MEMORY);
			set_option_merge_MaxMem (16);
		}
		else if (atoi((char*)maxmemory) <= 16)
		{
			mfprintf (stderr, PACKAGE_NAME": Warning! Low value '%s' for property <%s> in tag <%s>. Setting to 16Mbytes.\n",
				maxmemory, TRACE_MERGE, TRACE_MERGE_MAX_MEMORY);
			set_option_merge_MaxMem (16);
		}
		else
		{
			set_option_merge_MaxMem (atoi((char*)maxmemory));
		}
	}

	stopatpct_s = xmlGetProp_env(rank, current_tag, TRACE_MERGE_STOP_AT_PCT);
	if (stopatpct_s != NULL)
	{
		stopatpct = strtol((char *)stopatpct_s, NULL, 10);
		if (stopatpct <= 0 || stopatpct >= 100)
		{
			mfprintf(stderr, PACKAGE_NAME": Warning! Invalid value '%ld' for property <%s> in tag <%s>. This option will be ignored.\n", stopatpct, TRACE_MERGE, TRACE_MERGE_STOP_AT_PCT);
			stopatpct = 0;
		}
		set_option_merge_StopAtPercentage(stopatpct);

		XML_FREE(stopatpct_s);
	}

#if defined(MPI_SUPPORT)
	treefanout = xmlGetProp_env (rank, current_tag, TRACE_MERGE_TREE_FAN_OUT);
	if (treefanout != NULL)
	{
		if (atoi((char*)treefanout) > 1)
		{
			set_option_merge_TreeFanOut (atoi((char*)treefanout));
		}
		else
		{
			mfprintf (stderr, PACKAGE_NAME": Warning! Invalid value '%s' for property <%s> in tag <%s>.\n",
				treefanout, TRACE_MERGE, TRACE_MERGE_TREE_FAN_OUT);
		}
	}
#endif

	binary = xmlGetProp_env (rank, current_tag, TRACE_MERGE_BINARY);
	if (binary != NULL)
		set_merge_ExecutableFileName ((const char*)binary);

	jointstates = xmlGetProp_env (rank, current_tag, TRACE_MERGE_JOINT_STATES);
	if (jointstates != NULL && !xmlStrcasecmp (jointstates, xmlNO))
		set_option_merge_JointStates (FALSE);
	else
		set_option_merge_JointStates (TRUE);

	translate_addresses = xmlGetProp_env(rank, current_tag, TRACE_MERGE_TRANSLATE_ADDRESSES);
	sortaddresses = xmlGetProp_env (rank, current_tag, TRACE_MERGE_SORTADDRESSES);
	if (translate_addresses != NULL && !xmlStrcasecmp(translate_addresses, xmlNO))
	{
		set_option_merge_TranslateAddresses(FALSE);
		set_option_merge_SortAddresses (FALSE);
	}
	else
	{
		set_option_merge_TranslateAddresses(TRUE);

		if (sortaddresses != NULL && !xmlStrcasecmp(sortaddresses, xmlNO))
			set_option_merge_SortAddresses (FALSE);
		else
			set_option_merge_SortAddresses (TRUE);
	}

	translate_data_addresses = xmlGetProp_env(rank, current_tag, TRACE_MERGE_TRANSLATE_DATA_ADDRESSES);
	if (translate_data_addresses != NULL && !xmlStrcasecmp(translate_data_addresses, xmlNO))
		set_option_merge_TranslateDataAddresses(FALSE);
	else
		set_option_merge_TranslateDataAddresses(TRUE);

	sort_trace =  xmlGetProp_env(rank, current_tag, TRACE_MERGE_SORT_TRACE);
	if (sort_trace != NULL && !xmlStrcasecmp(sort_trace, xmlNO))
		set_option_merge_SortTrace(FALSE);
	else
		set_option_merge_SortTrace(TRUE);

	filename = (char*) xmlNodeListGetString_env (rank, xmldoc, current_tag->xmlChildrenNode, 1);
	if (filename == NULL || strlen(filename) == 0)
	{
	}
	else
	{
		set_merge_OutputFileName (TRACE_FILENAME, filename);
	}

	XML_FREE (synchronization);
	XML_FREE (sortaddresses);
	XML_FREE (binary);
#if defined(MPI_SUPPORT)
	XML_FREE (treefanout);
#endif
	XML_FREE (maxmemory);
	XML_FREE (jointstates);
	XML_FREE (keepmpits);
	XML_FREE (traceoverwrite);
	XML_FREE (translate_addresses);
	XML_FREE (translate_data_addresses);
	XML_FREE (sort_trace);
}
#endif

static void Parse_XML_CPU_Events (int rank, xmlDocPtr xmldoc, xmlNodePtr current_tag)
{
	xmlNodePtr tag;
	UNREFERENCED_PARAMETER(xmldoc);

	/* Parse all TAGs, and annotate them to use them later */
	tag = current_tag;
	while (tag != NULL)
	{
		/* Skip coments */
		if (!xmlStrcasecmp (tag->name, xmlTEXT) || !xmlStrcasecmp (tag->name, xmlCOMMENT))
		{
		}
		/* When do we have to emit a CPU event */
		else if (!xmlStrcasecmp (tag->name, TRACE_CPU_EVENTS))
		{
			xmlChar *enabled = xmlGetProp_env (rank, tag, TRACE_ENABLED);
			if (enabled != NULL && !xmlStrcasecmp (enabled, xmlYES))
			{

				xmlChar *frequency = xmlGetProp_env (rank, tag, TRACE_CPU_EVENTS_FREQUENCY);
				if (frequency != NULL)
				{
					if (atoi((char*)frequency) > 0)
					{
						MinimumCPUEventTime = __Extrae_Utils_getTimeFromStr ((const char*)frequency, (const char*) TRACE_CPU_EVENTS_FREQUENCY, rank);
						mfprintf(stdout, PACKAGE_NAME": CPU events will be emitted every %s.\n", frequency);
					} else
					{
						mfprintf (stderr, "Extrae: Warning! Value '%s' in <cpu-events [..] frequency=\"..\" /> is not recognized. Using '1's.\n", frequency);
					}
				}
				XML_FREE(frequency);

				xmlChar *changeOnly = xmlGetProp_env (rank, tag, TRACE_CPU_EVENTS_EMIT_ALWAYS);
				if (changeOnly != NULL && !xmlStrcasecmp (changeOnly, xmlYES))
				{
					AlwaysEmitCPUEvent = 1;
					mfprintf(stdout, PACKAGE_NAME": CPU events will always be emitted.\n");

				} else
				{
					AlwaysEmitCPUEvent = 0;
					mfprintf(stdout, PACKAGE_NAME": CPU events will only be emitted if CPU has changed.\n");
				}
				XML_FREE(changeOnly);

#if defined(NEW_OMP_SUPPORT)
				xmlChar *poi = xmlGetProp_env (rank, tag, TRACE_CPU_EVENTS_POI);
				if (poi != NULL)
				{
					int i = 0;
					char **poi_array;
					int num_pois = __Extrae_Utils_explode ((char *)poi, ",", &poi_array);
					for (i = 0; i < num_pois; i++)
					{
						if (!strcmp(poi_array[i], TRACE_CPU_EVENTS_OPENMP))
						{
							xtr_OMP_config_enable(OMP_ANNOTATE_CPU);
						}
					}
				}
				XML_FREE(poi)
#endif
			}
			XML_FREE(enabled);
		}
		tag = tag->next;
	}
}

/* Configure <others> related parameters */
static void Parse_XML_Others (int rank, xmlDocPtr xmldoc, xmlNodePtr current_tag)
{
	xmlNodePtr tag;

	/* Parse all TAGs, and annotate them to use them later */
	tag = current_tag->xmlChildrenNode;
	while (tag != NULL)
	{
		/* Skip coments */
		if (!xmlStrcasecmp (tag->name, xmlTEXT) || !xmlStrcasecmp (tag->name, xmlCOMMENT))
		{
		}
		/* Must the trace run for at least some time? */
		else if (!xmlStrcasecmp (tag->name, TRACE_MINIMUM_TIME))
		{
			xmlChar *enabled = xmlGetProp_env (rank, tag, TRACE_ENABLED);
			if (enabled != NULL && !xmlStrcasecmp (enabled, xmlYES))
			{
				char *str = (char*) xmlNodeListGetString_env (rank, xmldoc, tag->xmlChildrenNode, 1);
				if (str != NULL)
				{
					MinimumTracingTime = __Extrae_Utils_getTimeFromStr ((const char*)str,
					  (const char*) TRACE_MINIMUM_TIME,
					  rank);
					hasMinimumTracingTime = ( MinimumTracingTime != 0);
					if (MinimumTracingTime >= 1000000000)
					{
						mfprintf (stdout, PACKAGE_NAME": Minimum tracing time will be %llu seconds\n", MinimumTracingTime / 1000000000);
					}
					else if (MinimumTracingTime < 1000000000 && MinimumTracingTime > 0)
					{
						mfprintf (stdout, PACKAGE_NAME": Minimum tracing time will be %llu nanoseconds\n", MinimumTracingTime);
					}
				}
				XML_FREE(str);
			}
			XML_FREE(enabled);
		}
		else if (!xmlStrcasecmp (tag->name, TRACE_FINALIZE_ON_SIGNAL))
		{
			xmlChar *enabled = xmlGetProp_env (rank, tag, TRACE_ENABLED);
			if (enabled != NULL && !xmlStrcasecmp (enabled, xmlYES))
			{
				xmlChar *v = xmlGetProp_env (rank, tag, TRACE_FINALIZE_ON_SIGNAL_USR1);
				if (v != NULL && !xmlStrcasecmp (v, xmlYES))
					Signals_SetupFlushAndTerminate (SIGUSR1);
				XML_FREE(v);
				v = xmlGetProp_env (rank, tag, TRACE_FINALIZE_ON_SIGNAL_USR2);
				if (v != NULL && !xmlStrcasecmp (v, xmlYES))
					Signals_SetupFlushAndTerminate (SIGUSR2);
				XML_FREE(v);
				v = xmlGetProp_env (rank, tag, TRACE_FINALIZE_ON_SIGNAL_INT);
				if (v != NULL && !xmlStrcasecmp (v, xmlYES))
					Signals_SetupFlushAndTerminate (SIGINT);
				XML_FREE(v);
				v = xmlGetProp_env (rank, tag, TRACE_FINALIZE_ON_SIGNAL_QUIT);
				if (v != NULL && !xmlStrcasecmp (v, xmlYES))
					Signals_SetupFlushAndTerminate (SIGQUIT);
				XML_FREE(v);
				v = xmlGetProp_env (rank, tag, TRACE_FINALIZE_ON_SIGNAL_TERM);
				if (v != NULL && !xmlStrcasecmp (v, xmlYES))
					Signals_SetupFlushAndTerminate (SIGTERM);
				XML_FREE(v);
				v = xmlGetProp_env (rank, tag, TRACE_FINALIZE_ON_SIGNAL_XCPU);
				if (v != NULL && !xmlStrcasecmp (v, xmlYES))
					Signals_SetupFlushAndTerminate (SIGXCPU);
				XML_FREE(v);
				v = xmlGetProp_env (rank, tag, TRACE_FINALIZE_ON_SIGNAL_FPE);
				if (v != NULL && !xmlStrcasecmp (v, xmlYES))
					Signals_SetupFlushAndTerminate (SIGFPE);
				XML_FREE(v);
				v = xmlGetProp_env (rank, tag, TRACE_FINALIZE_ON_SIGNAL_SEGV);
				if (v != NULL && !xmlStrcasecmp (v, xmlYES))
					Signals_SetupFlushAndTerminate (SIGSEGV);
				XML_FREE(v);
				v = xmlGetProp_env (rank, tag, TRACE_FINALIZE_ON_SIGNAL_ABRT);
				if (v != NULL && !xmlStrcasecmp (v, xmlYES))
					Signals_SetupFlushAndTerminate (SIGABRT);
				XML_FREE(v);
			}
			XML_FREE(enabled);
		}
		else if (!xmlStrcasecmp (tag->name, TRACE_FLUSH_SAMPLE_BUFFER_AT_INST_POINT))
		{
			xmlChar *enabled = xmlGetProp_env (rank, tag, TRACE_ENABLED);
#if defined(SAMPLING_SUPPORT)
			if (enabled != NULL && !xmlStrcasecmp (enabled, xmlYES))
			{
				mfprintf (stdout, PACKAGE_NAME": Sampling buffers will be written at instrumentation points\n");
				Extrae_set_DumpBuffersAtInstrumentation (TRUE);
			}
			else
			{
				mfprintf (stdout, PACKAGE_NAME": Sampling buffers will NOT be written at instrumentation points\n");
				Extrae_set_DumpBuffersAtInstrumentation (FALSE);
			}
#endif
			XML_FREE(enabled);
		}
		else
		{
			mfprintf (stderr, PACKAGE_NAME": XML unknown tag '%s' at <Others> level\n", tag->name);
		}

		tag = tag->next;
	}
}

short int Parse_XML_File (int rank, int world_size, const char *filename)
{
	xmlNodePtr current_tag;
	xmlDocPtr  xmldoc;
	xmlNodePtr root_tag;
	char cwd[TMP_DIR_LEN];
	int DynamicMemoryInstrumentation = FALSE;
	int IOInstrumentation = FALSE;
	int SysCallInstrumentation = FALSE;
	short int ret = 0;

	/*
	* This initialize the library and check potential ABI mismatches
	* between the version it was compiled for and the actual shared
	* library used.
	*/
	LIBXML_TEST_VERSION;

	mfprintf (stdout, PACKAGE_NAME": Parsing the configuration file (%s) begins\n", filename);   
	xmldoc = xmlParseFile (filename);
	if (xmldoc != NULL)
	{
		root_tag = xmlDocGetRootElement (xmldoc);
		if (root_tag != NULL)
		{
			if (xmlStrcasecmp(root_tag->name, TRACE_TAG))
			{	
				mfprintf (stderr, PACKAGE_NAME": Invalid configuration file\n");
				ret = -1;
			}
			else
			{
				/*
					 Are the MPI & OpenMP tracing enabled? Is the tracing fully enabled? 
					 try to remember if these values have been changed previously by the
					 API routines.
				*/

				/* Full tracing control */
				char *tracehome = (char*) xmlGetProp_env (rank, root_tag, TRACE_HOME);
				xmlChar *traceenabled = xmlGetProp_env (rank, root_tag, TRACE_ENABLED);
				xmlChar *traceinitialmode = xmlGetProp_env (rank, root_tag, TRACE_INITIAL_MODE);
				xmlChar *tracetype = xmlGetProp_env (rank, root_tag, TRACE_TYPE);
				mpitrace_on = (traceenabled != NULL) && !xmlStrcasecmp (traceenabled, xmlYES);

				if (!mpitrace_on)
				{
					mfprintf (stdout, PACKAGE_NAME": Application has been linked or preloaded with mpitrace, BUT tracing is NOT set!\n");
				}
				else
				{
					if (tracehome != NULL)
					{
						strncpy (trace_home, tracehome, TMP_DIR_LEN);
						mfprintf (stdout, PACKAGE_NAME": Tracing package is located on %s\n", trace_home);
					}
					else
					{
						mfprintf (stdout, PACKAGE_NAME": Warning! <%s> tag has no <%s> property defined.\n", TRACE_TAG, TRACE_HOME);
					}

					if (traceinitialmode != NULL)
					{
						if (!xmlStrcasecmp (traceinitialmode, TRACE_DETAIL))
						{
							TMODE_setInitial (TRACE_MODE_DETAIL);
						}
#if defined(HAVE_BURST)
						else if (!xmlStrcasecmp (traceinitialmode, TRACE_BURSTS) ||
						  !xmlStrcasecmp (traceinitialmode, TRACE_BURST))
						{
							TMODE_setInitial (TRACE_MODE_BURST);
						}
#endif
						else
						{
							mfprintf (stdout, PACKAGE_NAME": Warning! Invalid value '%s' for property <%s> in tag <%s>.\n", traceinitialmode, TRACE_INITIAL_MODE, TRACE_TAG);
							TMODE_setInitial (TRACE_MODE_DETAIL);
						}
					}
					else
					{
						mfprintf (stdout, PACKAGE_NAME": Warning! Not given value for property <%s> in tag <%s>.\n", TRACE_INITIAL_MODE, TRACE_TAG);
						TMODE_setInitial (TRACE_MODE_DETAIL);
					}

					if (tracetype != NULL)
					{
						if (!xmlStrcasecmp (tracetype, TRACE_TYPE_PARAVER))
						{
							mfprintf (stdout, PACKAGE_NAME": Generating intermediate files for Paraver traces.\n");
							Clock_setType (REAL_CLOCK);
						}
						else if (!xmlStrcasecmp (tracetype, TRACE_TYPE_DIMEMAS))
						{
							mfprintf (stdout, PACKAGE_NAME": Generating intermediate files for Dimemas traces.\n");
							Clock_setType (USER_CLOCK);
						}
						else
						{
							mfprintf (stdout, PACKAGE_NAME": Warning! Invalid value '%s' for property <%s> in tag <%s>.\n", tracetype, TRACE_TYPE, TRACE_TAG);
							Clock_setType (REAL_CLOCK);
						}
					}
					else
					{
						mfprintf (stdout, PACKAGE_NAME": Warning! Not given value for property <%s> in tag <%s>.\n", TRACE_TYPE, TRACE_TAG);
						Clock_setType (REAL_CLOCK);
					}
				}
				XML_FREE(tracetype);
				XML_FREE(traceinitialmode);
				XML_FREE(traceenabled);
				XML_FREE(tracehome);

				current_tag = root_tag->xmlChildrenNode;
				while (current_tag != NULL && mpitrace_on)
				{
					/* Skip coments */
					if (!xmlStrcasecmp (current_tag->name, xmlTEXT) || !xmlStrcasecmp (current_tag->name, xmlCOMMENT))
					{
					}
					/* UF related information instrumentation */
					else if (!xmlStrcasecmp (current_tag->name, TRACE_USERFUNCTION))
					{
						xmlChar *enabled = xmlGetProp_env (rank, current_tag, TRACE_ENABLED);
						if (enabled != NULL && !xmlStrcasecmp (enabled, xmlYES))
							Parse_XML_UF (rank, current_tag);
						XML_FREE(enabled);
					}
					/* Callers related information instrumentation */
					else if (!xmlStrcasecmp (current_tag->name, TRACE_CALLERS))
					{
						xmlChar *enabled = xmlGetProp_env (rank, current_tag, TRACE_ENABLED);
						if (enabled != NULL && !xmlStrcasecmp (enabled, xmlYES))
							Parse_XML_Callers (rank, xmldoc, current_tag);
						XML_FREE(enabled);
					}
					/* CUDA related configuration */
					else if (!xmlStrcasecmp (current_tag->name, TRACE_CUDA))
					{
						xmlChar *enabled = xmlGetProp_env (rank, current_tag, TRACE_ENABLED);

						if (enabled != NULL && !xmlStrcasecmp (enabled, xmlYES))
						{
#if defined(CUDA_SUPPORT)
							Extrae_set_trace_GPU(TRUE);
							Parse_XML_CUDA(rank, current_tag);
#else
							mfprintf (stdout, PACKAGE_NAME": Warning! <%s> tag will be ignored. This library does not support CUDA.\n", TRACE_CUDA);
#endif
						}
#if defined(CUDA_SUPPORT)
						else
							Extrae_set_trace_GPU(FALSE);
#endif
						XML_FREE(enabled);
					}
					/* HIP related configuration */
					else if (!xmlStrcasecmp (current_tag->name, TRACE_HIP))
					{
						xmlChar *enabled = xmlGetProp_env (rank, current_tag, TRACE_ENABLED);

						if (enabled != NULL && !xmlStrcasecmp (enabled, xmlYES))
						{
#if defined(HIP_SUPPORT)
							Extrae_set_trace_GPU(TRUE);
							Parse_XML_HIP(rank, current_tag);
#else
							mfprintf (stdout, PACKAGE_NAME": Warning! <%s> tag will be ignored. This library does not support HIP.\n", TRACE_HIP);
#endif
						}
#if defined(HIP_SUPPORT)
						else
							Extrae_set_trace_GPU(FALSE);
#endif
						XML_FREE(enabled);
					}
					/* OpenCL related configuration */
					else if (!xmlStrcasecmp (current_tag->name, TRACE_OPENCL))
					{
						xmlChar *enabled = xmlGetProp_env (rank, current_tag, TRACE_ENABLED);

						if (enabled != NULL && !xmlStrcasecmp (enabled, xmlYES))
						{
#if defined(OPENCL_SUPPORT)
							Extrae_set_trace_OpenCL (TRUE);
#else
							mfprintf (stdout, PACKAGE_NAME": Warning! <%s> tag will be ignored. This library does not support OpenCL.\n", TRACE_OPENCL);
#endif
						}
#if defined(OPENCL_SUPPORT)
						else
							Extrae_set_trace_OpenCL (FALSE);
#endif

						XML_FREE(enabled);
					}
					/* MPI related configuration */
					else if (!xmlStrcasecmp (current_tag->name, TRACE_MPI))
					{
						xmlChar *enabled = xmlGetProp_env (rank, current_tag, TRACE_ENABLED);

						if (enabled != NULL && !xmlStrcasecmp (enabled, xmlYES))
						{
#if defined(MPI_SUPPORT)
							tracejant_mpi = TRUE;
							Parse_XML_MPI (rank, xmldoc, current_tag);
#else
							mfprintf (stdout, PACKAGE_NAME": Warning! <%s> tag will be ignored. This library does not support MPI.\n", TRACE_MPI);
#endif
						}
						else if (enabled != NULL && !xmlStrcasecmp (enabled, xmlNO))
							tracejant_mpi = FALSE;
						XML_FREE(enabled);
					}
					/* GASPI related configuration */
					else if (!xmlStrcasecmp(current_tag->name, TRACE_GASPI))
					{
						xmlChar *enabled = xmlGetProp_env(rank, current_tag, TRACE_ENABLED);

						if (enabled != NULL && !xmlStrcasecmp(enabled, xmlYES))
						{
#if defined(GASPI_SUPPORT)
							Extrae_set_trace_GASPI(TRUE);
							Parse_XML_GASPI(rank, current_tag);
#else
							mfprintf(stdout, PACKAGE_NAME
							    ": Warning! <%s> tag will be ignored. "
							    "This library does not support GASPI.\n",
							    TRACE_GASPI);
#endif
						}
#if defined(GASPI_SUPPORT)
						else if (enabled != NULL && !xmlStrcasecmp(enabled, xmlNO))
						{
							Extrae_set_trace_GASPI(FALSE);
						}
#endif
						XML_FREE(enabled);
					}
					/* Bursts related configuration */
					else if (!xmlStrcasecmp (current_tag->name, TRACE_BURSTS) || !xmlStrcasecmp (current_tag->name, TRACE_BURST))
					{
#if defined(HAVE_BURST)
						xmlChar *enabled = xmlGetProp_env (rank, current_tag, TRACE_ENABLED);
						if (enabled != NULL && !xmlStrcasecmp (enabled, xmlYES))
						{
							Parse_XML_Bursts (rank, current_tag);
						}
						XML_FREE(enabled);
#else
						mfprintf (stdout, PACKAGE_NAME
						    ": Warning! <%s> tag will be ignored. "
						    "This tracing library does not support burst mode.\n",
						    current_tag->name);
#endif
					}
					/* OpenMP related configuration */
					else if (!xmlStrcasecmp (current_tag->name, TRACE_OMP))
					{
						xmlChar *enabled = xmlGetProp_env (rank, current_tag, TRACE_ENABLED);
						if (enabled != NULL && !xmlStrcasecmp (enabled, xmlYES))
						{
#if defined(NEW_OMP_SUPPORT)
							tracejant_omp = TRUE;
							xtr_OMP_config_enable(OMP_ENABLED);
							Parse_XML_OMP (rank, xmldoc, current_tag);

#elif defined(OMP_SUPPORT) || defined(SMPSS_SUPPORT)
							tracejant_omp = TRUE;
							Parse_XML_OMP (rank, xmldoc, current_tag);
#else
							mfprintf (stdout, PACKAGE_NAME": Warning! <%s> tag will be ignored. This library does not support OpenMP.\n", TRACE_OMP);
							tracejant_omp = FALSE;
#endif
						}
						else
						{
							tracejant_omp = FALSE;
						}

						XML_FREE(enabled);
					}
					/* pthread related configuration */
					else if (!xmlStrcasecmp (current_tag->name, TRACE_PTHREAD))
					{
						xmlChar *enabled = xmlGetProp_env (rank, current_tag, TRACE_ENABLED);
						if (enabled != NULL && !xmlStrcasecmp (enabled, xmlYES))
						{
#if defined(PTHREAD_SUPPORT)
							Extrae_set_pthread_tracing (TRUE);
							Parse_XML_PTHREAD (rank, xmldoc, current_tag);
#else
							mfprintf (stdout, PACKAGE_NAME": Warning! <%s> tag will be ignored. This library does not support pthread.\n", TRACE_PTHREAD);
							Extrae_set_pthread_tracing (FALSE);
#endif
						}
						else
							Extrae_set_pthread_tracing (FALSE);
						XML_FREE(enabled);
					}
					/* time-based sampling configuration */
					else if (!xmlStrcasecmp (current_tag->name, TRACE_SAMPLING))
					{
						xmlChar *enabled = xmlGetProp_env (rank, current_tag, TRACE_ENABLED);
						if (enabled != NULL && !xmlStrcasecmp (enabled, xmlYES))
						{
#if defined(SAMPLING_SUPPORT)
							Parse_XML_Sampling (rank, current_tag);
#else
							mfprintf (stdout, PACKAGE_NAME": Warning! <%s> tag will be ignored. This library does not support sampling.\n", TRACE_SAMPLING);
#endif
						}
						XML_FREE(enabled);
					}
					/* Storage related configuration */
					else if (!xmlStrcasecmp (current_tag->name, TRACE_STORAGE))
					{
						xmlChar *enabled = xmlGetProp_env (rank, current_tag, TRACE_ENABLED);
						if (enabled != NULL && !xmlStrcasecmp (enabled, xmlYES))
							Parse_XML_Storage (rank, xmldoc, current_tag);
						XML_FREE(enabled);
					}
					/* Buffering related configuration */
					else if (!xmlStrcasecmp (current_tag->name, TRACE_BUFFER))
					{
						xmlChar *enabled = xmlGetProp_env (rank, current_tag, TRACE_ENABLED);
						if (enabled != NULL && !xmlStrcasecmp (enabled, xmlYES))
							Parse_XML_Buffer (rank, xmldoc, current_tag);
						XML_FREE(enabled);
					}
					/* Check for CPU event emission control */
					else if (!xmlStrcasecmp (current_tag->name, TRACE_CPU_EVENTS))
					{
						xmlChar *enabled = xmlGetProp_env (rank, current_tag, TRACE_ENABLED);
						if (enabled != NULL && !xmlStrcasecmp (enabled, xmlYES))
							Parse_XML_CPU_Events (rank, xmldoc, current_tag);
						XML_FREE(enabled);
					}
					/* Check if some other configuration info must be gathered */
					else if (!xmlStrcasecmp (current_tag->name, TRACE_OTHERS))
					{
						xmlChar *enabled = xmlGetProp_env (rank, current_tag, TRACE_ENABLED);
						if (enabled != NULL && !xmlStrcasecmp (enabled, xmlYES))
							Parse_XML_Others (rank, xmldoc, current_tag);
						XML_FREE(enabled);
					}
					/* Check if some kind of counters must be gathered */
					else if (!xmlStrcasecmp (current_tag->name, TRACE_COUNTERS))
					{
						xmlChar *enabled = xmlGetProp_env (rank, current_tag, TRACE_ENABLED);
						if (enabled != NULL && !xmlStrcasecmp (enabled, xmlYES))
							Parse_XML_Counters (rank, world_size, xmldoc, current_tag);
						XML_FREE(enabled);
					}
					/* Check for tracing control */
					else if (!xmlStrcasecmp (current_tag->name, TRACE_CONTROL))
					{
						xmlChar *enabled = xmlGetProp_env (rank, current_tag, TRACE_ENABLED);
						if (enabled != NULL && !xmlStrcasecmp (enabled, xmlYES))
							Parse_XML_TraceControl (rank, world_size, xmldoc, current_tag);
						XML_FREE(enabled);
					}
					/* Check for merging control */
					else if (!xmlStrcasecmp (current_tag->name, TRACE_MERGE))
					{
#if defined(EMBED_MERGE_IN_TRACE)
						xmlChar *enabled = xmlGetProp_env (rank, current_tag, TRACE_ENABLED);
						xmlChar *tracetype = xmlGetProp_env (rank, root_tag, TRACE_TYPE);
						if (enabled != NULL && !xmlStrcasecmp (enabled, xmlYES) && getenv("EXTRAE_DISABLE_MERGE") == NULL)
						{
							Parse_XML_Merge (rank, xmldoc, current_tag, tracetype);
							MergeAfterTracing = TRUE;
						}
						else
							MergeAfterTracing = FALSE;
						XML_FREE(tracetype);
						XML_FREE(enabled);
#else
						mfprintf (stdout, PACKAGE_NAME": Warning! <%s> tag will be ignored. This library does not have merging process embedded.\n", TRACE_MERGE);
#endif
					}
					/* Check for dynamic memory instrumentation */
					else if (!xmlStrcasecmp (current_tag->name, TRACE_DYNAMIC_MEMORY))
					{
#if defined(INSTRUMENT_DYNAMIC_MEMORY)
						xmlChar *enabled = xmlGetProp_env (rank, current_tag, TRACE_ENABLED);
						if (enabled != NULL && !xmlStrcasecmp (enabled, xmlYES))
						{
							Parse_XML_DynamicMemory (rank, current_tag);
							DynamicMemoryInstrumentation = TRUE;
						}
						XML_FREE(enabled);
#else
						mfprintf (stdout, PACKAGE_NAME": Warning! <%s> tag will be ignored. This library does not support instrumenting dynamic memory calls.\n", TRACE_DYNAMIC_MEMORY);
#endif
					}
					/* Check for basic I/O instrumentation */
					else if (!xmlStrcasecmp (current_tag->name, TRACE_IO))
					{
#if defined(INSTRUMENT_IO)
						xmlChar *enabled = xmlGetProp_env (rank, current_tag, TRACE_ENABLED);
						if (enabled != NULL && !xmlStrcasecmp (enabled, xmlYES))
						{
							IOInstrumentation = TRUE;

							xmlChar *internals = xmlGetProp_env (rank, current_tag, TRACE_IO_INTERNALS);
							if (internals != NULL && !xmlStrcasecmp (internals, xmlYES))
							{
								mfprintf (stdout, PACKAGE_NAME": Internals activated for I/O instrumentation.\n");
								xtr_IO_enable_internals();
							}
							XML_FREE(internals);
						}
						XML_FREE(enabled);


#else
						mfprintf (stdout, PACKAGE_NAME": Warning! <%s> tag will be ignored. This library does not support instrumenting I/O calls.\n", TRACE_IO);
#endif
					}
					/* Check for syscall instrumentation */
					else if (!xmlStrcasecmp (current_tag->name, TRACE_SYSCALL))
					{
#if defined(INSTRUMENT_SYSCALL)
						xmlChar *enabled = xmlGetProp_env (rank, current_tag, TRACE_ENABLED);
						if (enabled != NULL && !xmlStrcasecmp (enabled, xmlYES))
							SysCallInstrumentation = TRUE;
						XML_FREE(enabled);
#else
						mfprintf (stdout, PACKAGE_NAME": Warning! <%s> tag will be ignored. This library does not support instrumenting system calls.\n", TRACE_SYSCALL);
#endif
					}
					/* Check for intel pebs sampling */
					else if (!xmlStrcasecmp (current_tag->name, TRACE_PEBS_SAMPLING))
					{
#if defined(ENABLE_PEBS_SAMPLING)
						xmlChar *enabled = xmlGetProp_env (rank, current_tag, TRACE_ENABLED);
						if (enabled != NULL && !xmlStrcasecmp (enabled, xmlYES))
							Parse_XML_PEBS_Sampling (rank, xmldoc, current_tag);
						XML_FREE(enabled);
#else
						mfprintf (stdout, PACKAGE_NAME": Warning! <%s> tag will be ignored. This library does not support PEBS sampling.\n", TRACE_PEBS_SAMPLING);
#endif
					}
					/* Check for OpenACC instrumentation */
					else if (!xmlStrcasecmp(current_tag->name, TRACE_OPENACC))
					{
#if defined(OPENACC_SUPPORT)
						xmlChar *enabled = xmlGetProp_env(rank, current_tag, TRACE_ENABLED);
						if (enabled != NULL && !xmlStrcasecmp (enabled, xmlYES))
							Extrae_set_trace_OpenACC(TRUE);
						else
							Extrae_set_trace_OpenACC(FALSE);
						XML_FREE(enabled);
#else
						mfprintf (stdout, PACKAGE_NAME": Warning! <%s> tag will be ignored. This library does not support OPENACC instrumentation.\n", TRACE_OPENACC);
#endif
					}
					else
					{
						mfprintf (stderr, PACKAGE_NAME": Warning! XML unknown tag '%s'\n", current_tag->name);
					}

					current_tag = current_tag->next;
				}
			}
		}
		else
		{
			mfprintf (stderr, PACKAGE_NAME": Error! Empty mpitrace configuration file\n");
			ret = -1;
		}

		xmlFreeDoc (xmldoc);
	}
	else
	{
		mfprintf (stderr, PACKAGE_NAME": Error! xmlParseFile routine failed!\n");
		ret = -1;
	}

#if defined(PIC)
	mfprintf (stdout, PACKAGE_NAME": Dynamic memory instrumentation is %s.\n",
	  DynamicMemoryInstrumentation?"enabled":"disabled");
	setRequestedDynamicMemoryInstrumentation (DynamicMemoryInstrumentation);

	mfprintf (stdout, PACKAGE_NAME": Basic I/O memory instrumentation is %s.\n",
	  IOInstrumentation?"enabled":"disabled");
	setRequestedIOInstrumentation (IOInstrumentation);

  mfprintf (stdout, PACKAGE_NAME": System calls instrumentation is %s.\n",  
    SysCallInstrumentation?"enabled":"disabled");                                    
  setRequestedSysCallInstrumentation (SysCallInstrumentation);                            
#else
	if (DynamicMemoryInstrumentation)
		mfprintf (stdout, PACKAGE_NAME": Dynamic memory instrumentation cannot be enabled using static version of the instrumentation library.\n");

	if (IOInstrumentation)
		mfprintf (stdout, PACKAGE_NAME": I/O instrumentation cannot be enabled using static version of the instrumentation library.\n");

  if (SysCallInstrumentation)                                                        
    mfprintf (stdout, PACKAGE_NAME": System calls instrumentation cannot be enabled using static version of the instrumentation library.\n");
#endif

#if defined(OPENACC_SUPPORT)
	mfprintf (stdout, PACKAGE_NAME": OPENACC instrumentation is %s.\n",
	Extrae_get_trace_OpenACC()?"enabled":"disabled");
#endif

	mfprintf (stdout, PACKAGE_NAME": Parsing the configuration file (%s) has ended\n", filename);   

	/* If the tracing has been enabled, continue with the configuration */
	if (mpitrace_on)
	{
		char *res_cwd;

		/* Have the user proposed any program name? */
		if (!TracePrefixFound)
			strncpy (PROGRAM_NAME, "TRACE", strlen("TRACE")+1);

		/* Just gather now the variables related to the directories! */

		/* Start obtaining the current directory */
		res_cwd = getcwd (cwd, sizeof(cwd));

		/* Temporal directory must be checked against the configuration of the XML,
    	  and the current directory */
		if (temporal_d == NULL)
			if ((temporal_d = res_cwd) == NULL)
				temporal_d = ".";
		strcpy (tmp_dir, temporal_d);
		/* Force mkdir */
		__Extrae_Utils_mkdir_recursive (tmp_dir);

		/* Final directory must be checked against the configuration of the XML, 
  	    the temporal_directory and, finally, the current directory */
		if (final_d == NULL)
			final_d = temporal_d;

		if (strlen(final_d) > 0)
		{
			if (final_d[0] != '/')
				sprintf (final_dir, "%s/%s", res_cwd, final_d);
			else
				strcpy (final_dir, final_d);
		}
		else
			strcpy (final_dir, final_d);

		/* Force mkdir */
		__Extrae_Utils_mkdir_recursive (final_dir);

		if (strcmp (final_dir, tmp_dir) != 0)
		{
			mfprintf (stdout, PACKAGE_NAME": Temporal directory for the intermediate traces is %s\n", tmp_dir);
			mfprintf (stdout, PACKAGE_NAME": Final directory for the intermediate traces is %s\n", final_dir);
		}
		else
		{
			mfprintf (stdout, PACKAGE_NAME": Intermediate traces will be stored in %s\n", tmp_dir);
		}
	}

	/* Clean Up the memory allocated by LIBXML_TEST_VERSION */
	xmlCleanupParser();

	return ret;
}

#endif /* HAVE_XML2 */
