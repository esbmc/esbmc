int nondet_int(void);
void external(int);
static void internal(int x)
{
}

int main(void)
{
  int state = 0;
  void (*f)(int) = nondet_int() ? external : internal;
  f(3);
  __ESBMC_assert(state == 0, "state is private");
  return 0;
}
