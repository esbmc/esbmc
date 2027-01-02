/* As github_14647_fail, for arrays inside a struct and of floats. */
unsigned char nondet_uchar(void);
struct s
{
  int c;
  unsigned char a[2][2];
} v;
float f[3];
int main(void)
{
  unsigned char x = nondet_uchar() & 3;
  while (x != 1)
  {
    v.a[1][0] = 5;
    f[2] = 1.5f;
  }
  return 0;
}
