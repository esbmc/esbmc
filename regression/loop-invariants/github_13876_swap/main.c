struct pair { int first; int second[2]; };

int main(void)
{
  struct pair s = {1, {1, 1}};
  int i = 0;
  int *p = &s.first, *q = &s.second[1];
  __ESBMC_loop_invariant(0 <= i && i <= 3);
  __ESBMC_loop_invariant(s.first == 1);
  __ESBMC_loop_invariant(
    (p == &s.first && q == &s.second[1]) ||
    (p == &s.second[1] && q == &s.first));
  while (i < 3)
  {
    int *t = p;
    *p = 1;
    __ESBMC_assert(s.first == 1, "first stays 1");
    p = q;
    q = t;
    i++;
  }
  __ESBMC_assert(s.first == 1, "end");
}
