// The bound is 2^32 + 5: kept in 32 bits it would read as 5.
int main(void)
{
  for (long long i = 0; i < 4294967301LL; i++)
    __ESBMC_assert(i < 5, "the loop does not stop after 5 iterations");
  return 0;
}
