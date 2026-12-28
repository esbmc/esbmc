/* A read must not reuse the value of an earlier one once the location or the
 * memory may have changed (#5369). */
#include <assert.h>

unsigned long nondet_ulong(void);
void external(void);

static int *unresolved(void)
{
  return (int *)nondet_ulong();
}

static void index_changes(void)
{
  int *p = unresolved();
  int i = nondet_ulong() % 4;
  int a = p[i];
  i = i + 1;
  assert(a == p[i]);
}

static void pointer_changes(void)
{
  int *p = unresolved();
  int a = *p;
  p = unresolved();
  assert(a == *p);
}

static void aliased_object_written(void)
{
  int y = 0, *q = &y;
  int *p = unresolved();
  int a = *p;
  *q = 5;
  assert(a == *p);
}

static void function_without_body(void)
{
  int *p = unresolved();
  int a = *p;
  external();
  assert(a == *p);
}

static void written_on_one_branch(void)
{
  int *p = unresolved();
  int a = *p;
  if (nondet_ulong())
    *p = a + 1;
  assert(a == *p);
}

int main(void)
{
  index_changes();
  pointer_changes();
  aliased_object_written();
  function_without_body();
  written_on_one_branch();
  return 0;
}
