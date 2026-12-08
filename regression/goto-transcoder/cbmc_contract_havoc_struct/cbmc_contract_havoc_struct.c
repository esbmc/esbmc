struct S { int a; int b; };
struct S s, t;
_Bool nondet_bool(void);

int main(void)
{
  struct S *p = nondet_bool() ? &s : &t;
  int i = 0;
  while (i < 3)
    __CPROVER_assigns(i, *p)
    __CPROVER_loop_invariant(0 <= i && i <= 3)
  {
    p->a = i;
    i++;
  }
  __CPROVER_assert(i == 3, "loop done");
  return 0;
}
