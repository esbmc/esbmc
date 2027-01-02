/* Every visit differs from the earlier ones in one element only, so no state
   comes back. */
unsigned char a[4];
int main(void)
{
  for (; a[3] < 4; a[3]++)
    a[2] = 5;
  return 0;
}
