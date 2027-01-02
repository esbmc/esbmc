/* Bitwuzla does not decide an equality between constant arrays, so the
   recurrent-state check compares them element by element. The inductive step
   would show this too, so the flags leave it out. */
unsigned char nondet_uchar(void);
unsigned char a[4];
int main(void)
{
  unsigned char x = nondet_uchar() & 3;
  while (x != 1)
    a[2] = 5;
  return 0;
}
