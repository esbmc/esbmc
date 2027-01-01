/* The second call enters the loop past its head, after the first call skipped
 * the loop. It must not count as skipped too. Without the library no other
 * marker sees that the program ends. */
unsigned g;

static void f(unsigned mode, unsigned n)
{
  if (mode)
  {
    g = 1;
    goto in;
  }
  while (n > 0)
  {
    n--;
  in:
    g++;
  }
}

int main(void)
{
  f(0, 0);
  f(1, 5);
  return 0;
}
