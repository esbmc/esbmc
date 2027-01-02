#if defined(__unix__) || defined(__APPLE__) || defined(__MACH__)
#  include <errno.h>
#  include <search.h>
#  include <stddef.h>
#  include <stdlib.h>
#  include <string.h>

/* The table of hsearch(). It may hold more than hcreate() was asked for. */
struct __esbmc_entry
{
  ENTRY entry;
  struct __esbmc_entry *next;
};
static struct __esbmc_entry *__esbmc_entries = NULL;
static size_t __esbmc_room = 0;
static _Bool __esbmc_has_table = 0;

int hcreate(size_t count)
{
__ESBMC_HIDE:;
  if (__esbmc_has_table || nondet_bool())
  {
    errno = ENOMEM;
    return 0;
  }
  __esbmc_has_table = 1;
  __esbmc_room = nondet_ulong();
  __ESBMC_assume(__esbmc_room >= count);
  return 1;
}

void hdestroy(void)
{
__ESBMC_HIDE:;
  while (__esbmc_entries)
  {
    struct __esbmc_entry *next = __esbmc_entries->next;
    free(__esbmc_entries);
    __esbmc_entries = next;
  }
  __esbmc_has_table = 0;
  __esbmc_room = 0;
}

ENTRY *hsearch(ENTRY item, ACTION action)
{
__ESBMC_HIDE:;
  for (struct __esbmc_entry *e = __esbmc_entries; e; e = e->next)
    if (strcmp(e->entry.key, item.key) == 0)
      return &e->entry;
  struct __esbmc_entry *added = NULL;
  if (action == ENTER && __esbmc_room)
    added = malloc(sizeof(struct __esbmc_entry));
  if (!added)
  {
    errno = action == ENTER ? ENOMEM : ESRCH;
    return NULL;
  }
  __esbmc_room--;
  added->entry = item;
  added->next = __esbmc_entries;
  __esbmc_entries = added;
  return &added->entry;
}
#endif
