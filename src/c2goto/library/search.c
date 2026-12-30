#if defined(__unix__) || defined(__APPLE__) || defined(__MACH__)
#  include <search.h>
#  include <stddef.h>
#  include <string.h>

void *lfind(
  const void *key,
  const void *base,
  size_t *count,
  size_t size,
  int (*compare)(const void *, const void *))
{
__ESBMC_HIDE:;
  const char *element = base;
  for (size_t i = 0; i < *count; i++, element += size)
    if (compare(key, element) == 0)
      return (void *)element;
  return NULL;
}

/* Appends KEY when no element equals it. */
void *lsearch(
  const void *key,
  void *base,
  size_t *count,
  size_t size,
  int (*compare)(const void *, const void *))
{
__ESBMC_HIDE:;
  void *found = lfind(key, base, count, size, compare);
  if (found)
    return found;
  return memcpy((char *)base + (*count)++ * size, key, size);
}

/* An element of a doubly linked list starts with a pointer to the next element
   and one to the previous. */
void insque(void *element, void *previous)
{
__ESBMC_HIDE:;
  void **link = element, **before = previous;
  void **after = before ? before[0] : NULL;
  link[0] = after;
  link[1] = before;
  if (before)
    before[0] = link;
  if (after)
    after[1] = link;
}

void remque(void *element)
{
__ESBMC_HIDE:;
  void **link = element;
  void **after = link[0], **before = link[1];
  if (after)
    after[1] = before;
  if (before)
    before[0] = after;
}
#endif
