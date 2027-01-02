/* An array too large to compare element by element is compared whole. */
unsigned char nondet_uchar(void);
int a[300];
int main(void)
{
  unsigned char x = nondet_uchar(), i = 0;
  while (x != 1)
  {
    a[i % 8] = x;
    i = (i + 1) % 2;
  }
  return 0;
}
