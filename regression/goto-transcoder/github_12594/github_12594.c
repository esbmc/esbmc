static const unsigned long DUMMY = 5;

int main(void)
{
  const unsigned long *p = &DUMMY;
  int i = 0;
  while (i < 3)
    __CPROVER_assigns(i, *(unsigned long *)p)
    __CPROVER_loop_invariant(0 <= i && i <= 3)
  {
    i++;
  }
  __CPROVER_assert(i == 3, "done");
  return 0;
}
