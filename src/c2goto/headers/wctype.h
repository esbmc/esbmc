#ifndef __ESBMC_WCTYPE_H
#define __ESBMC_WCTYPE_H

#define __need_wint_t
#include <__esbmc/stddefs.h>
#include <stddef.h>

#ifndef WEOF
#  define WEOF ((wint_t)-1)
#endif

/* The SDK of macOS defines the functions below inline, on top of tables that
 * have no model, so this copy declares them for library/wctype.c instead. */
__ESBMC_C_CPP_BEGIN

typedef unsigned long wctype_t;
typedef unsigned long wctrans_t;

int iswalnum(wint_t c);
int iswalpha(wint_t c);
int iswblank(wint_t c);
int iswcntrl(wint_t c);
int iswdigit(wint_t c);
int iswgraph(wint_t c);
int iswlower(wint_t c);
int iswprint(wint_t c);
int iswpunct(wint_t c);
int iswspace(wint_t c);
int iswupper(wint_t c);
int iswxdigit(wint_t c);
wint_t towlower(wint_t c);
wint_t towupper(wint_t c);

/* No model: the results are nondeterministic. */
wctype_t wctype(const char *name);
int iswctype(wint_t c, wctype_t type);
wctrans_t wctrans(const char *name);
wint_t towctrans(wint_t c, wctrans_t map);

__ESBMC_C_CPP_END

#endif
