/* The inner loop is never entered, so no state satisfies its entry condition.
 * Assuming it would hide the exits of the outer loop (#14603). */
char a[1000];

int main(void)
{
  unsigned i = 0, n = 1000;
  for (unsigned j = 0; j != 5; j++)
    while (i < n && a[i] != 0)
      i++;
  return 0;
}
