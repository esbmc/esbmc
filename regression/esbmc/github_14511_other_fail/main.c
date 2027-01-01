/* A pointer that holds another function than `one` still gives any result. */
typedef int (*F)(void);
F nd(void);
int nondet_int(void);

static int one(void)
{
  return 1;
}

int main(void)
{
  F a = nd();
  int any = nondet_int();
  if (a == one || any)
  {
    int r = a();
    __ESBMC_assert(a != one || r == 1, "one returns 1");
    __ESBMC_assert(a == one || r == 1, "another function returns 1");
  }
  return 0;
}
