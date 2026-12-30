void reach_error(void)
{
  __ESBMC_assert(0, "reach_error");
}
int nondet_int(void);

static void run(void (*f)(void))
{
  f();
}

int main(void)
{
  void (*r)(void (*)(void)) = run;
  r(reach_error);
  return 0;
}
