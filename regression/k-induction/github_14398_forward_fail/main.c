// #14398: a loop longer than the bound leaves the forward condition undecided;
// it is not a violated property.
int main(void)
{
  int s = 0;
  for (int i = 0; i < 4; i++)
    s++;
  __ESBMC_assert(s == 4, "s is 4");
  return 0;
}
