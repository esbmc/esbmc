// #13295: every call passes n = 2048, so the loop is unrolled as if its bound
// were that constant.
unsigned char nondet_uchar(void);

struct s
{
  unsigned char a[2048];
  int flag;
} g;

void via_pointer(unsigned char (*dest)[], int n)
{
  for (int i = 0; i < n; i++)
    (*dest)[i] = nondet_uchar();
}

int main(void)
{
  via_pointer(&g.a, 2048);
  __ESBMC_assert(g.flag == 0, "the loop writes only a");
  return 0;
}
