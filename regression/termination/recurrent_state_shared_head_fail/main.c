// Both jumps to body are back edges of one head. The loop runs forever when the
// first __VERIFIER_nondet_int() at test is always 1.
int __VERIFIER_nondet_int(void);

int main(void)
{
  int state = 0;
  goto test;
body:
  if (__VERIFIER_nondet_int())
    state = 1;
  else
    state = 0;
test:
  if (__VERIFIER_nondet_int())
    goto body;
  else if (state != 0)
    goto body;
  return 0;
}
