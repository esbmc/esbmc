int i, k;

void g(void)
{
}

int main(void)
{
  for (i = 0; i < 3; i++)
  {
    g();
    while (nondet_int())
      k = i;
  }
  __ESBMC_assert(k <= 2, "k keeps its range");
  return 0;
}
