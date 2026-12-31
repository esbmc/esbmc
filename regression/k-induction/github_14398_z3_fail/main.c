// #14398: the only assertion fails after the fourth iteration, past --unwind 3.
int main(void)
{
  int s = 0;
  for (int i = 0; i < 4; i++)
    s++;
  __ESBMC_assert(s != 4, "s is not 4");
  return 0;
}
