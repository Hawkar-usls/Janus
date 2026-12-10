import unittest
from mcp_gateway.akinator_inquiry import ask,read_link
class TestInquiry(unittest.TestCase):
    def test_deny(self):
        with self.assertRaises(ValueError): ask(None,"gateway","private_genesis_world","has_role")
    def test_unknown(self):
        class Broken:
            def get_main_head(self,repo): raise RuntimeError()
        self.assertEqual(ask(Broken(),"gateway","guardian_cortex","has_role")["status"],"UNKNOWN")
if __name__=="__main__": unittest.main()
