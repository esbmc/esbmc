int nondet_int();

void fill(int *p)
{
  for (int i = 0; i < 3; ++i)
  {
    if (nondet_int())
      return;
    p[i] = 7;
  }
}

int main()
{
  int *p = new int[3];
  fill(p);
  __ESBMC_assert(p[0] == 7, "the loop can stop before p[0]");
  delete[] p;
}
