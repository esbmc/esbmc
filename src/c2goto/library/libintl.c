#include <stddef.h>
#include <string.h>

void __ESBMC_havoc_object(void *);

/* The models remember the caller's string instead of copying it, as a copy loop
 * would spend the unwinding bound of a program that names its message catalog
 * at the start of main. A heap string may be freed later, so it is not kept.
 * glibc documents these functions as thread-safe, hence the atomic sections. */
static _Bool __esbmc_intl_on_heap(const char *s)
{
__ESBMC_HIDE:;
  return __ESBMC_is_dynamic[__ESBMC_POINTER_OBJECT(s)];
}

static char *__esbmc_intl_any_name(void)
{
__ESBMC_HIDE:;
  static char name[4096];
  __ESBMC_havoc_object(name);
  name[sizeof(name) - 1] = '\0';
  return name;
}

char *bindtextdomain(const char *domainname, const char *dirname)
{
__ESBMC_HIDE:;
  /* The only binding made, unless any_binding: then every directory is
   * possible. */
  static const char *bound_domain = NULL, *bound_dir = NULL;
  static _Bool any_binding = 0;

  __ESBMC_assert(
    domainname != NULL, "bindtextdomain called with NULL domainname");
  __ESBMC_assert(
    *domainname != '\0', "bindtextdomain called with empty domainname");

  // If dirname is NULL, query current binding
  if (dirname == NULL)
  {
    static char default_dir[256] = "/usr/share/locale";
    char *dir = default_dir;
    __ESBMC_atomic_begin();
    if (any_binding)
      dir = __esbmc_intl_any_name();
    else if (bound_domain != NULL && strcmp(domainname, bound_domain) == 0)
      dir = (char *)bound_dir;
    __ESBMC_atomic_end();
    return dir;
  }

  // Non-deterministically model success or failure
  _Bool success = nondet_bool();

  if (!success)
    return NULL;

  __ESBMC_atomic_begin();
  if (
    bound_domain != NULL || __esbmc_intl_on_heap(domainname) ||
    __esbmc_intl_on_heap(dirname))
    any_binding = 1;
  else
  {
    bound_domain = domainname;
    bound_dir = dirname;
  }
  __ESBMC_atomic_end();

  // On success, return the directory name
  return (char *)dirname;
}

char *textdomain(const char *domainname)
{
__ESBMC_HIDE:;
  static char default_domain[256] = "messages";
  /* NULL if the domain was set from a heap string. */
  static const char *current_domain = default_domain;

  // If domainname is NULL, query current domain
  if (domainname == NULL)
  {
    __ESBMC_atomic_begin();
    char *current = (char *)current_domain;
    if (current == NULL)
      current = __esbmc_intl_any_name();
    __ESBMC_atomic_end();
    return current;
  }

  __ESBMC_assert(
    *domainname != '\0', "textdomain called with empty domainname");

  // Non-deterministically model success or failure
  _Bool success = nondet_bool();

  if (!success)
    return NULL;

  __ESBMC_atomic_begin();
  current_domain = __esbmc_intl_on_heap(domainname) ? NULL : domainname;
  __ESBMC_atomic_end();

  // On success, return the domain name
  return (char *)domainname;
}
