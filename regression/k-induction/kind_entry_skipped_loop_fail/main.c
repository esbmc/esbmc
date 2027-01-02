char a[7];

// The second loop is never entered, as a[7] is outside the array and reads as 0.
// Assuming its test without the entry flag would drop every state, and the
// program would be proved at k = 2. The violation is found at k = 8.
int main(void)
{
  unsigned n = 0, x = 0, *p = &x;
  while (n != 7)
    n++;
  while (a[n] != 0)
  {
    *p = *p + 1;
    n++;
  }
}
