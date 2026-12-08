int a, b;
int nondet_int(void);

int main(void)
{
  int *p = nondet_int() ? &a : &b;
  *p = 5;
  __ESBMC_assert(a != 5, "a written");
  return 0;
}
