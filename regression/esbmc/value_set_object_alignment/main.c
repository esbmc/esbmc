/* A value set prints the alignment its object states, or 1. */
_Alignas(16) static int aligned;
static int plain;

int main(void)
{
  int *p = &aligned;
  int *q = &plain;
  return *p + *q;
}
