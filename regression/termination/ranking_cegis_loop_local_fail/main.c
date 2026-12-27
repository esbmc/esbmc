// t is a new variable in every iteration, so its decrements do not add up.
extern int __VERIFIER_nondet_int(void);

int main(void)
{
  int x = 1, y = 1;
  while (x > 0 || y > 0)
  {
    int t;
    __ESBMC_assume(t > 0);
    t--;
  }
  return 0;
}
