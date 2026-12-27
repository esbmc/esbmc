// x + y decreases until x wraps from 0 to 255.
extern int __VERIFIER_nondet_int(void);

int main(void)
{
  unsigned char x = 3, y = 1;
  while (x > 0 || y > 0)
    x--;
  return 0;
}
