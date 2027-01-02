extern unsigned char __VERIFIER_nondet_uchar(void);

unsigned char a[8], b[16];

void fill(unsigned char (*dest)[], int n)
{
  for (int i = 0; i < n; i++)
    (*dest)[i] = __VERIFIER_nondet_uchar() % 8;
}

int main(void)
{
  fill(&a, 8);
  fill(&b, 16);
  __ESBMC_assert(b[15] < 8, "the last element is in range");
}
