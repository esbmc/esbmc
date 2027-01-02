
#pragma once

#include <__esbmc/stddefs.h>

#include <stddef.h> /* size_t */

__ESBMC_C_CPP_BEGIN

/* C17 7.22: exit(EXIT_SUCCESS) must be equivalent to exit(0). These were
   inverted, so a program returning EXIT_SUCCESS reported failure and one
   returning EXIT_FAILURE reported success. */
#define EXIT_SUCCESS 0
#define EXIT_FAILURE 1

typedef struct {
	int quot;
	int rem;
} div_t;

typedef struct {
	long quot;
	long rem;
} ldiv_t;

typedef struct {
	long long quot;
	long long rem;
} lldiv_t;

void * malloc ( size_t size );
void free(void *p);

int posix_memalign(void **memptr, size_t alignment, size_t size);
void *aligned_alloc(size_t align, size_t size);

int system(const char * command);

void * bsearch(const void * key, const void * base, size_t num, size_t size,
		int (*comparator)(const void *, const void *));

void qsort(void * base, size_t num, size_t size,
		int (*comparator)(const void *, const void *));

#if !defined(_WIN32) && (!defined(__STRICT_ANSI__) || defined(_GNU_SOURCE))
#ifdef __APPLE__
void qsort_r(void *base, size_t num, size_t size, void *arg,
		int (*comparator)(void *, const void *, const void *));
#else
void qsort_r(void *base, size_t num, size_t size,
		int (*comparator)(const void *, const void *, void *), void *arg);
#endif
#endif

int abs(int n);
long labs(long n);
long long llabs(long long n);

void * realloc(void * ptr, size_t size);

void * calloc(size_t num, size_t size);

div_t div(int numerator, int denominator);

long int labs(long int n);

ldiv_t ldiv(long int numerator, long int denominator);

lldiv_t lldiv(long long int numerator, long long int denominator);

int mblen(const char * pmb, size_t max);

int mbtowc(wchar_t *__ESBMC_restrict pwc, const char *__ESBMC_restrict pmb, size_t max);

int wctomb(char * pmb, wchar_t character);

size_t mbstowcs(wchar_t *__ESBMC_restrict wcstr, const char *__ESBMC_restrict mbstr, size_t max);

size_t wcstombs(char *__ESBMC_restrict mbstr, const wchar_t *__ESBMC_restrict wcstr, size_t max);

double atof(const char * str);

int atoi(const char * str);

long int atol(const char * str);

long long atoll(const char *str);

#if 0
char get_char(int digit); //Converter from digit ie 0123456789 to char '0'......'9'

void rev(char *); //reverse function ;
#endif

float strtof(const char *__ESBMC_restrict str, char **__ESBMC_restrict endptr);
double strtod(const char *__ESBMC_restrict str, char **__ESBMC_restrict endptr);
long double strtold(const char *__ESBMC_restrict str, char **__ESBMC_restrict endptr);

long int strtol(const char *__ESBMC_restrict str, char **__ESBMC_restrict endptr, int base);
long long int strtoll(const char *__ESBMC_restrict str, char **__ESBMC_restrict endptr, int base);

unsigned long int strtoul(const char *__ESBMC_restrict str, char **__ESBMC_restrict endptr, int base);
unsigned long long int strtoull(const char *__ESBMC_restrict str, char **__ESBMC_restrict endptr, int base);

#ifndef __APPLE__
void *reallocarray(void *ptr, size_t nmemb, size_t size);
#endif

char * getenv(const char * name);

#ifndef _WIN32
/* POSIX.1-2008 */
int setenv(const char *name, const char *value, int overwrite);
int unsetenv(const char *name);
int putenv(char *text);
char *realpath(
  const char *__ESBMC_restrict path,
  char *__ESBMC_restrict resolved);
#endif

void exit(int status);

void abort(void);

void _Exit(int status);

int atexit(void (*function)(void));

/* C11 7.22.4.3, 7.22.4.7 */
int at_quick_exit(void (*function)(void));

void quick_exit(int status);

#define RAND_MAX        2147483647

int rand(void);

int rand_r(unsigned int *seedp);

long random(void);

void srandom(unsigned int seed);

#if !defined(_WIN32) && (!defined(__STRICT_ANSI__) || defined(_GNU_SOURCE))
double drand48(void);
double erand48(unsigned short state[3]);
long lrand48(void);
long nrand48(unsigned short state[3]);
long mrand48(void);
long jrand48(unsigned short state[3]);
void srand48(long seed);
unsigned short *seed48(unsigned short state[3]);
char *mktemp(char *name);
int getsubopt(char **options, char *const *names, char **value);
#endif

void srand(unsigned int s);

#ifndef _WIN32
/* POSIX.1-2008 */
int mkstemp(char *name);
char *mkdtemp(char *name);
#endif

__ESBMC_C_CPP_END
