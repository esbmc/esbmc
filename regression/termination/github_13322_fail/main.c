/* #13322: the loop runs forever while go stays nonzero. Every way into it
 * passes test, past its head, which the body falls into; the loop's state
 * comes back there. */
extern int __VERIFIER_nondet_int(void);
int main(void)
{
  int go, x;
  goto test;
body:
  x = __VERIFIER_nondet_int();
test:
  go = __VERIFIER_nondet_int();
  if (go)
    goto body;
  return 0;
}
