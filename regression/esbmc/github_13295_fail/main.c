// #13295: the claim is false, and only a run past all 32 iterations shows it;
// --max-k-step 6 does not get there unless the loop is unrolled first.
unsigned char nondet_uchar(void);

struct s
{
  unsigned char a[32];
  int flag;
} g;

void via_pointer(unsigned char (*dest)[], int n)
{
  for (int i = 0; i < n; i++)
    (*dest)[i] = nondet_uchar();
}

int main(void)
{
  via_pointer(&g.a, 32);
  __ESBMC_assert(g.flag != 0, "the loop leaves flag alone");
  return 0;
}
