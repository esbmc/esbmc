struct port
{
  unsigned int m0, m1, m2, m3, m4, m5, m6, m7;
};
static struct port ports[1];
unsigned int nondet_uint();

int main()
{
  unsigned int k = nondet_uint();
  __ESBMC_assume(k < 6);
  unsigned long base = (unsigned long)ports;
  ports[0].m1 = 1;
  *((unsigned int *)(base + 4 * (1 + k))) = 7;
  __ESBMC_assert(ports[0].m1 == 1 || k == 0, "other members keep their value");
  __ESBMC_assert(ports[0].m0 == 0, "member below the store is untouched");
  __ESBMC_assert(ports[0].m7 == 0, "member above the store is untouched");
  if (k == 2)
    __ESBMC_assert(ports[0].m3 == 7, "store lands in the selected member");
  return 0;
}
