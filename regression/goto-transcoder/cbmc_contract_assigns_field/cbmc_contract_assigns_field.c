struct pair { int a; int b; };

int main(void)
{
  struct pair s = {0, 42};
  int i = 0;
  while (i < 3)
    __CPROVER_assigns(i, s.a)
    __CPROVER_loop_invariant(0 <= i && i <= 3)
  {
    s.a = i;
    i++;
  }
  __CPROVER_assert(s.b == 42, "b is not a target");
  return 0;
}
