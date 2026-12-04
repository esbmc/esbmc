/* CBMC fills ia by its int elements, so ia[0] == 1 and the assertion fails;
   the adapter's byte fill gives 0x01010101 (#11424). */
int main(void)
{
  int ia[2];
  char *c = (char *)ia;
  __CPROVER_array_set(c, 1);
  __CPROVER_assert(ia[0] == 0x01010101, "byte fill");
  return 0;
}
