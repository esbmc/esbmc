int nondet_int(void);

void f(int depth)
{
  __ESBMC_assert(depth < 2, "depth");
  for (int i = 0; i < nondet_int(); ++i)
    f(depth + 1);
}

int main(void)
{
  f(0);
  return 0;
}
