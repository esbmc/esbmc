int nondet_int(void);
int main(void) {
  __ESBMC_assert(1, "one\ntwo");
  if (nondet_int())
    goto end;
end:;
}
