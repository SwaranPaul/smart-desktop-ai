"""Quick test to verify the auto-type deduplication fix works."""

from main import _compute_continuation, _strip_duplication

print("=" * 60)
print("TEST 1: print(\" is incomplete, suggestion is print(\"hello\")")
print("=" * 60)
ocr = 'a = 10\nfor i in range(a):\n    print("'
suggestion = '1. If you want to print a message:\n    print("hello")'
r = _compute_continuation(ocr, suggestion)
print(f"  is_incomplete: {r['is_incomplete_line']}")
print(f"  continue:      {repr(r['insert_continue_line'])}")
print(f"  new_line:      {repr(r['insert_new_line'])}")
assert r["is_incomplete_line"] == True, "Should detect incomplete line"
assert "print(" not in r["insert_continue_line"], "Should NOT duplicate print("
print("  >> PASSED\n")

print("=" * 60)
print("TEST 2: for loop complete, needs print(i) on next line")
print("=" * 60)
ocr2 = 'a = 10\nfor i in range(a):'
suggestion2 = '1. If you want to print numbers:\n    a = 10\n    for i in range(a):\n        print(i)'
r2 = _compute_continuation(ocr2, suggestion2)
print(f"  is_incomplete: {r2['is_incomplete_line']}")
print(f"  continue:      {repr(r2['insert_continue_line'])}")
print(f"  new_line:      {repr(r2['insert_new_line'])}")
assert r2["is_incomplete_line"] == False, "Line should be complete"
assert "print(i)" in r2["insert_new_line"], "New line should have print(i)"
print("  >> PASSED\n")

print("=" * 60)
print("TEST 3: _strip_duplication removes duplicated prefix")
print("=" * 60)
result = _strip_duplication('print("hello")', 'a = 10\nprint("')
print(f"  result: {repr(result)}")
assert result == 'hello")', f"Expected 'hello\")' but got {repr(result)}"
print("  >> PASSED\n")

print("=" * 60)
print("TEST 4: _strip_duplication doesn't modify non-duplicated text")
print("=" * 60)
result2 = _strip_duplication('hello")', 'a = 10\nprint("')
print(f"  result: {repr(result2)}")
assert result2 == 'hello")', f"Expected 'hello\")' unchanged but got {repr(result2)}"
print("  >> PASSED\n")

print("=" * 60)
print("TEST 5: x = inp -> x = input(\"Enter: \")")
print("=" * 60)
ocr5 = 'x = inp'
suggestion5 = '1. If you want user input:\n    x = input("Enter: ")'
r5 = _compute_continuation(ocr5, suggestion5)
print(f"  is_incomplete: {r5['is_incomplete_line']}")
print(f"  continue:      {repr(r5['insert_continue_line'])}")
assert r5["is_incomplete_line"] == True
assert r5["insert_continue_line"].startswith("ut("), f"Should start with 'ut(' but got {repr(r5['insert_continue_line'])}"
print("  >> PASSED\n")

print("ALL 5 TESTS PASSED!")

