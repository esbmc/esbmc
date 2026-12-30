unsigned nondet_uint(void);

int main(void)
{
  int s = 0;
  for (int i = 0; i < 4; i++)
    s++;

  // Runs only once k passes 4, which keeps the forward condition at k = 5
  // busy until the base case is done with k = 4.
  unsigned x = 0;
  for (int a = 0; a < 4; a++)
    for (int b = 0; b < 4; b++)
      for (int c = 0; c < 4; c++)
        for (int d = 0; d < 4; d++)
          for (int e = 0; e < 4; e++)
            for (int f = 0; f < 4; f++)
              for (int g = 0; g < 3; g++)
                x += nondet_uint();

  __ESBMC_assert(s != 4, "s is not 4");
  return 0;
}
