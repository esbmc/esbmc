/* Reading all 2^40 elements of a for the witness ran out of memory. Two inputs
   that differ only in elements the program never reads are the same one. */
int main(void)
{
  char a[1UL << 40];
  __ESBMC_assert(a[1UL << 39] < 5 || a[1UL << 39] > 7, "middle");
  return 0;
}
