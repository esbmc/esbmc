#ifdef _MINGW
#  define __declspec /* hacks */
#endif

#ifdef _MSVC
#  define _INC_TIME_INL
#  define time crt_time
#endif
#include <errno.h>
#include <limits.h>
#include <string.h>
#include <sys/time.h>
#include <time.h>
#undef time
#undef difftime
#undef clock
#undef mktime
#undef timegm
#undef localtime
#undef gmtime
#undef localtime_r
#undef gmtime_r
#undef asctime
#undef ctime
#undef asctime_r
#undef ctime_r
#undef strftime
#undef strptime
#undef timespec_get
#undef clock_getres
#undef clock_gettime
#undef clock_settime
#undef clock_nanosleep
#undef nanosleep
#undef timer_create
#undef timer_delete
#undef timer_settime
#undef timer_gettime
#undef timer_getoverrun
#undef clock_getcpuclockid
#undef tzset
#undef getdate

#ifndef TIME_UTC
#  define TIME_UTC 1
#endif

/* Nondet declarations for custom types (built-in nondet_int/long/etc.
   are auto-declared by the compiler, but time_t/clock_t need explicit decls) */
time_t __VERIFIER_nondet_time_t();
clock_t __VERIFIER_nondet_clock_t();

void pthread_testcancel(void);

/* ── Ghost state for localtime/mktime roundtrip ── */
static struct tm __esbmc_localtime_buf;
static time_t __esbmc_localtime_last_input;
static struct tm __esbmc_localtime_out;
static _Bool __esbmc_localtime_called;

/* ── Ghost state for repeated mktime calls ── */
static struct tm __esbmc_mktime_out;
static time_t __esbmc_mktime_last_result;
static _Bool __esbmc_mktime_called;

/* ── Ghost state for gmtime/timegm roundtrip ── */
static struct tm __esbmc_gmtime_buf;
static time_t __esbmc_gmtime_last_input;
static struct tm __esbmc_gmtime_out;

/* ── Static string buffers for asctime/ctime ── */
static char __esbmc_asctime_buf[26];
static char __esbmc_ctime_buf[26];

/* ── Helper: fill struct tm with constrained nondet values ── */
static void __esbmc_fill_tm_nondet(struct tm *t)
{
__ESBMC_HIDE:;
  t->tm_sec = nondet_int();
  __ESBMC_assume(t->tm_sec >= 0 && t->tm_sec <= 60);
  t->tm_min = nondet_int();
  __ESBMC_assume(t->tm_min >= 0 && t->tm_min <= 59);
  t->tm_hour = nondet_int();
  __ESBMC_assume(t->tm_hour >= 0 && t->tm_hour <= 23);
  t->tm_mday = nondet_int();
  __ESBMC_assume(t->tm_mday >= 1 && t->tm_mday <= 31);
  t->tm_mon = nondet_int();
  __ESBMC_assume(t->tm_mon >= 0 && t->tm_mon <= 11);
  t->tm_year = nondet_int();
  t->tm_wday = nondet_int();
  __ESBMC_assume(t->tm_wday >= 0 && t->tm_wday <= 6);
  t->tm_yday = nondet_int();
  __ESBMC_assume(t->tm_yday >= 0 && t->tm_yday <= 365);
  t->tm_isdst = nondet_int();
  __ESBMC_assume(t->tm_isdst >= -1 && t->tm_isdst <= 1);
}

/* ── time ── */
time_t time(time_t *tloc)
{
__ESBMC_HIDE:;
  time_t res = __VERIFIER_nondet_time_t();
  if (tloc)
    *tloc = res;
  return res;
}

/* ── gettimeofday, settimeofday (POSIX) ── */
/* The program's struct timeval can differ from that of this file in the type of
 * tv_usec, so write through a struct that it cannot redefine. */
struct __esbmc_timeval
{
  time_t tv_sec;
  long tv_usec;
};

int gettimeofday(struct timeval *tv, struct timezone *tz)
{
__ESBMC_HIDE:;
  if (tv)
  {
    struct __esbmc_timeval now;
    now.tv_sec = __VERIFIER_nondet_time_t();
    now.tv_usec = nondet_long();
    __ESBMC_assume(now.tv_usec >= 0 && now.tv_usec <= 999999);
    *(struct __esbmc_timeval *)tv = now;
  }
  if (tz)
  {
    tz->tz_minuteswest = nondet_int();
    tz->tz_dsttime = nondet_int();
  }
  return 0;
}

int settimeofday(const struct timeval *tv, const struct timezone *tz)
{
__ESBMC_HIDE:;
  /* Setting the clock needs a privilege. */
  return nondet_bool() ? 0 : -1;
}

/* ── difftime ── */
/* high - low for high >= low, which can exceed the range of time_t */
static unsigned long long __esbmc_time_distance(time_t high, time_t low)
{
__ESBMC_HIDE:;
  if (high >= 0 && low < 0)
    return (unsigned long long)high + (unsigned long long)-(low + 1) + 1;
  return high - low;
}

double difftime(time_t end, time_t beginning)
{
__ESBMC_HIDE:;
  if (end >= beginning)
    return (double)__esbmc_time_distance(end, beginning);
  else
    return -(double)__esbmc_time_distance(beginning, end);
}

/* ── clock ── */
clock_t clock(void)
{
__ESBMC_HIDE:;
  return __VERIFIER_nondet_clock_t();
}

/* ── localtime ── */
struct tm *localtime(const time_t *timer)
{
__ESBMC_HIDE:;
  __ESBMC_assert(timer != NULL, "localtime argument must not be NULL");
  __esbmc_localtime_last_input = *timer;
  __esbmc_fill_tm_nondet(&__esbmc_localtime_buf);
  __esbmc_localtime_out = __esbmc_localtime_buf;
  __esbmc_localtime_called = 1;
  return &__esbmc_localtime_buf;
}

/* ── gmtime ── */
struct tm *gmtime(const time_t *timer)
{
__ESBMC_HIDE:;
  __ESBMC_assert(timer != NULL, "gmtime argument must not be NULL");
  __esbmc_gmtime_last_input = *timer;
  __esbmc_fill_tm_nondet(&__esbmc_gmtime_buf);
  __esbmc_gmtime_out = __esbmc_gmtime_buf;
  return &__esbmc_gmtime_buf;
}

/* ── localtime_r ── */
struct tm *localtime_r(const time_t *timer, struct tm *buf)
{
__ESBMC_HIDE:;
  __ESBMC_assert(timer != NULL, "localtime_r timer must not be NULL");
  __ESBMC_assert(buf != NULL, "localtime_r result buffer must not be NULL");
  __esbmc_fill_tm_nondet(buf);
  return buf;
}

/* ── gmtime_r ── */
struct tm *gmtime_r(const time_t *timer, struct tm *buf)
{
__ESBMC_HIDE:;
  __ESBMC_assert(timer != NULL, "gmtime_r timer must not be NULL");
  __ESBMC_assert(buf != NULL, "gmtime_r result buffer must not be NULL");
  __esbmc_fill_tm_nondet(buf);
  return buf;
}

/* Years below are biased by a multiple of the 400-year cycle, so that every int
   tm_year gives a non-negative year, and days are counted from 1 March of
   biased year 0. Unsigned arithmetic that never wraps keeps the overflow claims
   raised in here few. */
#define __ESBMC_YEAR_BIAS (400 * 10000000LL)
#define __ESBMC_EPOCH_DAY (146097 * 10000000LL + 719468)

/* Days up to y-m-d (m in [1,12]) in the proleptic Gregorian calendar;
   days_from_civil/civil_from_days are H. Hinnant's "chrono-Compatible
   Low-Level Date Algorithms". */
static unsigned long long
__esbmc_days_from_civil(unsigned long long y, unsigned m, unsigned d)
{
__ESBMC_HIDE:;
  y -= m <= 2;
  unsigned yoe = y % 400;
  unsigned doy = (153 * (m > 2 ? m - 3 : m + 9) + 2) / 5 + d - 1;
  return y / 400 * 146097 + yoe * 365 + yoe / 4 - yoe / 100 + doy;
}

static void __esbmc_civil_from_days(
  unsigned long long days,
  unsigned long long *y,
  unsigned *m,
  unsigned *d)
{
__ESBMC_HIDE:;
  unsigned doe = days % 146097;
  unsigned yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
  unsigned doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
  unsigned mp = (5 * doy + 2) / 153;
  *d = doy - (153 * mp + 2) / 5 + 1;
  *m = mp < 10 ? mp + 3 : mp - 9;
  *y = days / 146097 * 400 + yoe + (*m <= 2);
}

/* Whether the calendar time in t is the one in saved. */
static _Bool __esbmc_same_date(const struct tm *t, const struct tm *saved)
{
__ESBMC_HIDE:;
  return t->tm_sec == saved->tm_sec && t->tm_min == saved->tm_min &&
         t->tm_hour == saved->tm_hour && t->tm_mday == saved->tm_mday &&
         t->tm_mon == saved->tm_mon && t->tm_year == saved->tm_year;
}

/* Moves the date by shift seconds and normalises every field: an out-of-range
   tm_sec carries into tm_min and on up to tm_year, and tm_wday/tm_yday are
   recomputed. Sets *result to the date's time in a zone offset seconds ahead of
   UTC. Like glibc's EOVERFLOW, fails and leaves the date alone when the year
   does not fit tm_year or the time does not fit time_t. */
static _Bool
__esbmc_normalize_tm(struct tm *timeptr, int shift, int offset, time_t *result)
{
__ESBMC_HIDE:;
  /* rest stays below 2^48 in magnitude. */
  const long long rest_bias = 1LL << 48;
  unsigned long long months =
    12LL * timeptr->tm_year + timeptr->tm_mon + 12 * (__ESBMC_YEAR_BIAS + 1900);
  long long rest = 86400 * (timeptr->tm_mday - 1LL) +
                   3600LL * timeptr->tm_hour + 60LL * timeptr->tm_min +
                   timeptr->tm_sec + shift;
  unsigned long long secs =
    86400 * __esbmc_days_from_civil(months / 12, months % 12 + 1, 1) +
    (unsigned long long)(rest + rest_bias) - rest_bias;
  unsigned long long days = secs / 86400;
  unsigned sec_of_day = secs % 86400;

  unsigned long long y;
  unsigned m, d;
  __esbmc_civil_from_days(days, &y, &m, &d);
  /* secs is below 2^62; the mask makes that plain to the overflow check. */
  long long t =
    (long long)(secs & ((1ULL << 62) - 1)) - 86400 * __ESBMC_EPOCH_DAY - offset;
  const unsigned long long min_year = __ESBMC_YEAR_BIAS + 1900 + INT_MIN;
  if (y < min_year || y - min_year > UINT_MAX || (time_t)t != t)
    return 0;

  timeptr->tm_sec = sec_of_day % 60;
  timeptr->tm_min = sec_of_day / 60 % 60;
  timeptr->tm_hour = sec_of_day / 3600;
  timeptr->tm_mday = d;
  timeptr->tm_mon = m - 1;
  timeptr->tm_year = (long long)(unsigned)(y - min_year) + INT_MIN;
  /* Day 0 is a Wednesday. */
  timeptr->tm_wday = (days + 3) % 7;
  timeptr->tm_yday = days - __esbmc_days_from_civil(y, 1, 1);
  *result = t;
  return 1;
}

/* ── mktime ── */
time_t mktime(struct tm *timeptr)
{
__ESBMC_HIDE:;
  __ESBMC_assert(timeptr != NULL, "mktime argument must not be NULL");
  if (timeptr == NULL)
    return (time_t)-1;

  /* A date that localtime or mktime produced is already normalised and maps
     back to its time. */
  if (
    __esbmc_localtime_called &&
    __esbmc_same_date(timeptr, &__esbmc_localtime_out) &&
    timeptr->tm_isdst == __esbmc_localtime_out.tm_isdst)
  {
    *timeptr = __esbmc_localtime_out;
    return __esbmc_localtime_last_input;
  }
  if (
    __esbmc_mktime_called && __esbmc_same_date(timeptr, &__esbmc_mktime_out) &&
    timeptr->tm_isdst == __esbmc_mktime_out.tm_isdst)
  {
    *timeptr = __esbmc_mktime_out;
    return __esbmc_mktime_last_result;
  }

  /* The time zone is unknown. mktime moves the clock when tm_isdst disagrees
     with the zone or a clock change skipped the time. Moves of up to two hours
     in steps of 30 minutes are modelled; the few historical ones outside that,
     such as the day Samoa skipped in 2011, are not. */
  int half_hours = nondet_int();
  __ESBMC_assume(half_hours >= -4 && half_hours <= 4);
  /* POSIX TZ allows an offset of up to 24:59:59, plus an hour of DST. */
  int offset = nondet_int();
  __ESBMC_assume(offset > -26 * 3600 && offset < 26 * 3600);
  time_t result;
  if (!__esbmc_normalize_tm(timeptr, half_hours * 1800, offset, &result))
    return (time_t)-1;

  timeptr->tm_isdst = nondet_bool();
  __esbmc_mktime_out = *timeptr;
  __esbmc_mktime_last_result = result;
  __esbmc_mktime_called = 1;
  return result;
}

/* ── timegm (GNU/BSD) ── */
/* mktime's UTC counterpart, with no time zone or DST to account for. */
time_t timegm(struct tm *timeptr)
{
__ESBMC_HIDE:;
  __ESBMC_assert(timeptr != NULL, "timegm argument must not be NULL");
  if (timeptr == NULL)
    return (time_t)-1;

  timeptr->tm_isdst = 0;
  /* gmtime's buffer, unchanged since gmtime filled it, maps back to the
     time gmtime was given. */
  if (
    timeptr == &__esbmc_gmtime_buf &&
    __esbmc_same_date(timeptr, &__esbmc_gmtime_out))
    return __esbmc_gmtime_last_input;

  time_t result;
  return __esbmc_normalize_tm(timeptr, 0, 0, &result) ? result : (time_t)-1;
}

/* C17 7.27.3.1: the result has the form "Sun Sep 16 01:03:52 1973\n\0";
 * a year outside 1000-9999 is undefined behaviour, so it is always 25
 * characters long. */
static char *__esbmc_fill_asctime(char *buf)
{
__ESBMC_HIDE:;
  for (int i = 0; i < 24; i++)
  {
    buf[i] = nondet_char();
    __ESBMC_assume(buf[i] != '\0');
  }
  buf[3] = buf[7] = buf[10] = buf[19] = ' ';
  buf[13] = buf[16] = ':';
  buf[24] = '\n';
  buf[25] = '\0';
  return buf;
}

/* ── asctime ── */
char *asctime(const struct tm *timeptr)
{
__ESBMC_HIDE:;
  __ESBMC_assert(timeptr != NULL, "asctime argument must not be NULL");
  return __esbmc_fill_asctime(__esbmc_asctime_buf);
}

/* ── ctime ── */
char *ctime(const time_t *timer)
{
__ESBMC_HIDE:;
  __ESBMC_assert(timer != NULL, "ctime argument must not be NULL");
  return __esbmc_fill_asctime(__esbmc_ctime_buf);
}

/* ── strftime ── */
size_t
strftime(char *s, size_t maxsize, const char *format, const struct tm *timeptr)
{
__ESBMC_HIDE:;
  __ESBMC_assert(format != NULL, "strftime format must not be NULL");
  __ESBMC_assert(timeptr != NULL, "strftime timeptr must not be NULL");

  if (maxsize == 0)
    return 0;

  size_t result = nondet_uint();
  __ESBMC_assume(result <= maxsize - 1);
  if (result > 0)
  {
    /* C17 7.27.3.5: result characters come before the terminating null. They
       are copied, not stored in a loop, because a loop over a large buffer does
       not converge under --incremental-bmc. */
    char text[result];
    __ESBMC_assume(text[0] != '\0');
    memcpy(s, text, result);
    s[result] = '\0';
  }
  return result;
}

/* ── timespec_get (C11) ── */
int timespec_get(struct timespec *ts, int base)
{
__ESBMC_HIDE:;
  __ESBMC_assert(ts != NULL, "timespec_get ts must not be NULL");
  if (base == TIME_UTC)
  {
    ts->tv_sec = nondet_long();
    ts->tv_nsec = nondet_long();
    __ESBMC_assume(ts->tv_nsec >= 0 && ts->tv_nsec <= 999999999L);
    return TIME_UTC;
  }
  return 0;
}

/* ── asctime_r (POSIX reentrant) ── */
char *asctime_r(const struct tm *timeptr, char *buf)
{
__ESBMC_HIDE:;
  __ESBMC_assert(timeptr != NULL, "asctime_r timeptr must not be NULL");
  __ESBMC_assert(buf != NULL, "asctime_r buf must not be NULL");
  return __esbmc_fill_asctime(buf);
}

/* ── ctime_r (POSIX reentrant) ── */
char *ctime_r(const time_t *timer, char *buf)
{
__ESBMC_HIDE:;
  __ESBMC_assert(timer != NULL, "ctime_r timer must not be NULL");
  __ESBMC_assert(buf != NULL, "ctime_r buf must not be NULL");
  return __esbmc_fill_asctime(buf);
}

/* ── strptime (POSIX string parsing) ── */
char *strptime(const char *s, const char *format, struct tm *tm)
{
__ESBMC_HIDE:;
  __ESBMC_assert(s != NULL, "strptime s must not be NULL");
  __ESBMC_assert(format != NULL, "strptime format must not be NULL");
  __ESBMC_assert(tm != NULL, "strptime tm must not be NULL");

  /* Nondeterministically fill tm with valid values */
  __esbmc_fill_tm_nondet(tm);

  /* Return either NULL (parse failure) or pointer into s (success) */
  _Bool success = nondet_bool();
  if (success)
  {
    /* The first character not parsed, which is the terminating null when the
       whole string matched. */
    size_t parsed = nondet_ulong();
    __ESBMC_assume(parsed <= strlen(s));
    return (char *)s + parsed;
  }
  return (char *)0;
}

/* ── Helper: fill timespec with constrained nondet values ── */
static void __esbmc_fill_timespec_nondet(struct timespec *ts)
{
__ESBMC_HIDE:;
  ts->tv_sec = nondet_long();
  ts->tv_nsec = nondet_long();
  __ESBMC_assume(ts->tv_nsec >= 0 && ts->tv_nsec <= 999999999L);
}

/* ── clock_getres (POSIX) ── */
int clock_getres(clockid_t clk_id, struct timespec *res)
{
__ESBMC_HIDE:;
  /* clk_id validation: only known clock IDs are valid */
  _Bool valid_clock =
    clk_id == CLOCK_REALTIME || clk_id == CLOCK_MONOTONIC ||
    clk_id == CLOCK_PROCESS_CPUTIME_ID || clk_id == CLOCK_THREAD_CPUTIME_ID ||
    clk_id == CLOCK_MONOTONIC_RAW || clk_id == CLOCK_REALTIME_COARSE ||
    clk_id == CLOCK_MONOTONIC_COARSE || clk_id == CLOCK_BOOTTIME;

  if (!valid_clock)
    return -1;

  if (res != (struct timespec *)0)
  {
    /* Typical resolution is 1ns for high-res clocks, 1ms for coarse */
    res->tv_sec = 0;
    if (clk_id == CLOCK_REALTIME_COARSE || clk_id == CLOCK_MONOTONIC_COARSE)
      res->tv_nsec = 1000000L; /* 1ms */
    else
      res->tv_nsec = 1L; /* 1ns */
  }
  return 0;
}

/* ── clock_gettime (POSIX) ── */
int clock_gettime(clockid_t clk_id, struct timespec *tp)
{
__ESBMC_HIDE:;
  __ESBMC_assert(tp != NULL, "clock_gettime tp must not be NULL");

  /* clk_id validation */
  _Bool valid_clock =
    clk_id == CLOCK_REALTIME || clk_id == CLOCK_MONOTONIC ||
    clk_id == CLOCK_PROCESS_CPUTIME_ID || clk_id == CLOCK_THREAD_CPUTIME_ID ||
    clk_id == CLOCK_MONOTONIC_RAW || clk_id == CLOCK_REALTIME_COARSE ||
    clk_id == CLOCK_MONOTONIC_COARSE || clk_id == CLOCK_BOOTTIME;

  if (!valid_clock)
    return -1;

  __esbmc_fill_timespec_nondet(tp);
  /* For monotonic clocks, time should be non-negative */
  if (
    clk_id == CLOCK_MONOTONIC || clk_id == CLOCK_MONOTONIC_RAW ||
    clk_id == CLOCK_MONOTONIC_COARSE || clk_id == CLOCK_BOOTTIME)
  {
    __ESBMC_assume(tp->tv_sec >= 0);
  }
  return 0;
}

/* ── clock_settime (POSIX) ── */
int clock_settime(clockid_t clk_id, const struct timespec *tp)
{
__ESBMC_HIDE:;
  __ESBMC_assert(tp != NULL, "clock_settime tp must not be NULL");

  /* Only CLOCK_REALTIME can be set (requires privileges) */
  if (clk_id != CLOCK_REALTIME)
    return -1;

  /* Validate timespec */
  if (tp->tv_nsec < 0 || tp->tv_nsec > 999999999L)
    return -1;

  /* Nondeterministically succeed or fail (may lack permissions) */
  return nondet_bool() ? 0 : -1;
}

/* ── clock_nanosleep (POSIX) ── */
int clock_nanosleep(
  clockid_t clk_id,
  int flags,
  const struct timespec *request,
  struct timespec *remain)
{
__ESBMC_HIDE:;
  pthread_testcancel();
  __ESBMC_assert(request != NULL, "clock_nanosleep request must not be NULL");

  /* clk_id validation (CPU time clocks not allowed) */
  _Bool valid_clock = clk_id == CLOCK_REALTIME || clk_id == CLOCK_MONOTONIC ||
                      clk_id == CLOCK_BOOTTIME;

  if (!valid_clock)
    return 22; /* EINVAL */

  /* Validate timespec */
  if (request->tv_nsec < 0 || request->tv_nsec > 999999999L)
    return 22; /* EINVAL */

  /* For relative sleep, request must be non-negative */
  if (!(flags & TIMER_ABSTIME) && request->tv_sec < 0)
    return 22; /* EINVAL */

  /* Nondeterministically: complete successfully or be interrupted */
  _Bool interrupted = nondet_bool();
  if (interrupted && remain != (struct timespec *)0 && !(flags & TIMER_ABSTIME))
  {
    /* Set remaining time to some value less than requested */
    remain->tv_sec = nondet_long();
    remain->tv_nsec = nondet_long();
    __ESBMC_assume(remain->tv_sec >= 0);
    __ESBMC_assume(remain->tv_nsec >= 0 && remain->tv_nsec <= 999999999L);
    return 4; /* EINTR */
  }
  return 0;
}

/* ── nanosleep (POSIX) ── */
int nanosleep(const struct timespec *req, struct timespec *rem)
{
__ESBMC_HIDE:;
  pthread_testcancel();
  __ESBMC_assert(req != NULL, "nanosleep req must not be NULL");

  /* Validate timespec */
  if (req->tv_sec < 0 || req->tv_nsec < 0 || req->tv_nsec > 999999999L)
    return -1;

  /* Nondeterministically: complete successfully or be interrupted */
  if (!nondet_bool())
    return 0;
  if (rem != (struct timespec *)0)
  {
    /* Set remaining time to some value less than requested */
    rem->tv_sec = nondet_long();
    rem->tv_nsec = nondet_long();
    __ESBMC_assume(rem->tv_sec >= 0);
    __ESBMC_assume(rem->tv_nsec >= 0 && rem->tv_nsec <= 999999999L);
  }
  errno = EINTR;
  return -1;
}

/* ── POSIX timezone variables ── */
int daylight = 0;
long timezone = 0;
char *tzname[2] = {0, 0};

/* ── getdate error variable ── */
int getdate_err = 0;

/* ── Static buffer for getdate ── */
static struct tm __esbmc_getdate_buf;

/* ── timer_create (POSIX) ── */
int timer_create(clockid_t clockid, struct sigevent *sevp, timer_t *timerid)
{
__ESBMC_HIDE:;
  __ESBMC_assert(timerid != NULL, "timer_create timerid must not be NULL");

  /* clk_id validation */
  _Bool valid_clock = clockid == CLOCK_REALTIME || clockid == CLOCK_MONOTONIC ||
                      clockid == CLOCK_PROCESS_CPUTIME_ID ||
                      clockid == CLOCK_THREAD_CPUTIME_ID;

  if (!valid_clock)
    return -1;

  /* Nondeterministically succeed or fail */
  if (nondet_bool())
  {
    *timerid = (timer_t)nondet_ulong();
    return 0;
  }
  return -1;
}

/* ── timer_delete (POSIX) ── */
int timer_delete(timer_t timerid)
{
__ESBMC_HIDE:;
  /* Nondeterministically succeed or fail (invalid timer ID) */
  return nondet_bool() ? 0 : -1;
}

/* ── timer_settime (POSIX) ── */
int timer_settime(
  timer_t timerid,
  int flags,
  const struct itimerspec *new_value,
  struct itimerspec *old_value)
{
__ESBMC_HIDE:;
  __ESBMC_assert(new_value != NULL, "timer_settime new_value must not be NULL");

  /* Validate timespec values */
  if (
    new_value->it_value.tv_nsec < 0 ||
    new_value->it_value.tv_nsec > 999999999L ||
    new_value->it_interval.tv_nsec < 0 ||
    new_value->it_interval.tv_nsec > 999999999L)
  {
    return -1;
  }

  /* If old_value is provided, fill with nondet values */
  if (old_value != (struct itimerspec *)0)
  {
    __esbmc_fill_timespec_nondet(&old_value->it_value);
    __esbmc_fill_timespec_nondet(&old_value->it_interval);
  }

  /* Nondeterministically succeed or fail */
  return nondet_bool() ? 0 : -1;
}

/* ── timer_gettime (POSIX) ── */
int timer_gettime(timer_t timerid, struct itimerspec *curr_value)
{
__ESBMC_HIDE:;
  __ESBMC_assert(
    curr_value != NULL, "timer_gettime curr_value must not be NULL");

  /* Fill with nondet values representing remaining time */
  __esbmc_fill_timespec_nondet(&curr_value->it_value);
  __esbmc_fill_timespec_nondet(&curr_value->it_interval);

  /* Nondeterministically succeed or fail */
  return nondet_bool() ? 0 : -1;
}

/* ── timer_getoverrun (POSIX) ── */
int timer_getoverrun(timer_t timerid)
{
__ESBMC_HIDE:;
  /* Return nondet overrun count (0 or positive), or -1 on error */
  _Bool success = nondet_bool();
  if (success)
  {
    int overrun = nondet_int();
    __ESBMC_assume(overrun >= 0);
    return overrun;
  }
  return -1;
}

/* ── clock_getcpuclockid (POSIX) ── */
int clock_getcpuclockid(pid_t pid, clockid_t *clock_id)
{
__ESBMC_HIDE:;
  __ESBMC_assert(
    clock_id != NULL, "clock_getcpuclockid clock_id must not be NULL");

  /* pid 0 means current process - always valid */
  /* Other PIDs may not exist */
  if (pid == 0 || nondet_bool())
  {
    /* Return a CPU-time clock ID for the process */
    *clock_id = CLOCK_PROCESS_CPUTIME_ID;
    return 0;
  }
  return 3; /* ESRCH - no such process */
}

/* POSIX gives a time zone abbreviation at least three characters; six is
   _POSIX_TZNAME_MAX, and longer ones are not modelled. */
static char __esbmc_tzname_buf[2][7];

static char *__esbmc_fill_tzname(char *buf)
{
__ESBMC_HIDE:;
  buf[0] = nondet_char();
  buf[1] = nondet_char();
  buf[2] = nondet_char();
  __ESBMC_assume(buf[0] != '\0' && buf[1] != '\0' && buf[2] != '\0');
  buf[3] = nondet_char();
  buf[4] = nondet_char();
  buf[5] = nondet_char();
  buf[6] = '\0';
  return buf;
}

/* ── tzset (POSIX) ── */
void tzset(void)
{
__ESBMC_HIDE:;
  /* Fill timezone variables with nondet values */
  daylight = nondet_int();
  __ESBMC_assume(daylight == 0 || daylight == 1);
  timezone = nondet_long();
  tzname[0] = __esbmc_fill_tzname(__esbmc_tzname_buf[0]);
  tzname[1] = __esbmc_fill_tzname(__esbmc_tzname_buf[1]);
}

/* ── getdate (POSIX XSI) ── */
struct tm *getdate(const char *string)
{
__ESBMC_HIDE:;
  __ESBMC_assert(string != NULL, "getdate string must not be NULL");

  /* Nondeterministically succeed or fail */
  if (nondet_bool())
  {
    __esbmc_fill_tm_nondet(&__esbmc_getdate_buf);
    return &__esbmc_getdate_buf;
  }

  /* Set error code (1-8 are valid POSIX error codes for getdate) */
  getdate_err = nondet_int();
  __ESBMC_assume(getdate_err >= 1 && getdate_err <= 8);
  return (struct tm *)0;
}
