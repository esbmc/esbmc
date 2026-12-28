#include <locale.h>
#include <stddef.h>

void __ESBMC_havoc_object(void *);

char *setlocale(int category, const char *locale)
{
__ESBMC_HIDE:;
  /* One bit per category that may not be in the "C" locale, which every
   * category is in at program startup (C11 7.11.1.1p4). */
  static unsigned not_c = 0;

  if (category < 0 || category >= 32)
    return NULL;
  unsigned selected = category == LC_ALL ? ~0u : 1u << category;

  if (locale != NULL)
  {
    // Non-deterministically model success or failure
    _Bool success = nondet_bool();
    if (!success)
      return NULL;

    if (locale[0] == 'C' && locale[1] == '\0')
      not_c &= ~selected;
    else
      not_c |= selected;
  }

  if ((not_c & selected) == 0)
    return "C";

  /* The name of any other locale is implementation-defined, as is the one
   * LC_ALL has once its categories differ. glibc's longest is below 4096. */
  static char name[4096];
  __ESBMC_havoc_object(name);
  __ESBMC_assume(name[0] != '\0');
  name[sizeof(name) - 1] = '\0';
  return name;
}
