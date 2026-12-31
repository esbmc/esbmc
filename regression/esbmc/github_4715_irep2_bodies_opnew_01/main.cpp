// Exercises a bare `operator new(sizeof(T))` call under --irep2-bodies
// (V.4.4, esbmc#4715). The size argument is a folded `sizeof` constant whose
// element type rides the "#c_sizeof_type" attribute; that attribute is dropped
// when the body round-trips through IREP2, leaving the allocation a nil-subtype
// `new void` that crashed the conversion. The operator-new lowering falls back
// to an integer spanning the requested bytes.
#define NULL 0
int *p;
int main()
{
  p = (int *)operator new(sizeof(int));
  __ESBMC_assert(p != NULL, "allocation is non-null");
  *p = 7;
  __ESBMC_assert(*p == 7, "operator new storage holds an int");
  return 0;
}
