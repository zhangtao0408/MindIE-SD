#!/usr/bin/env python
# coding=utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

import unittest
from mindiesd.parallel.utils.rank_generator import generate_masked_orthogonal_rank_groups, RankGenerator


class TestGenerateMaskedOrthogonalRankGroups(unittest.TestCase):
    def test_basic_functionality(self):
        """Test basic functionality of generate_masked_orthogonal_rank_groups"""
        # Test with simple case: world_size=8, parallel_size=[2, 2, 2], mask=[True, False, True]
        world_size = 8
        parallel_size = [2, 2, 2]  # tp=2, pp=2, dp=2
        mask = [True, False, True]  # tp-dp group
        
        result = generate_masked_orthogonal_rank_groups(world_size, parallel_size, mask)
        
        # Expected result: 4 groups (since pp_size=2, and mask excludes pp)
        self.assertEqual(len(result), 4)
        
        # Each group should have 2 ranks (since tp_size=2 * dp_size=2 / 4 groups = 2)
        for group in result:
            self.assertEqual(len(group), 2)
    
    def test_mask_all_true(self):
        """Test with all mask values True"""
        world_size = 8
        parallel_size = [2, 2, 2]
        mask = [True, True, True]
        
        result = generate_masked_orthogonal_rank_groups(world_size, parallel_size, mask)
        
        # Should return a single group with all ranks
        self.assertEqual(len(result), 1)
        self.assertEqual(len(result[0]), world_size)
        self.assertEqual(set(result[0]), set(range(world_size)))
    
    def test_mask_all_false(self):
        """Test with all mask values False"""
        world_size = 8
        parallel_size = [2, 2, 2]
        mask = [False, False, False]
        
        result = generate_masked_orthogonal_rank_groups(world_size, parallel_size, mask)
        
        # Should return world_size groups, each with a single rank
        self.assertEqual(len(result), world_size)
        for i, group in enumerate(result):
            self.assertEqual(len(group), 1)
            self.assertEqual(group[0], i)
    
    def test_different_parallel_sizes(self):
        """Test with different parallel sizes"""
        world_size = 12
        parallel_size = [3, 2, 2]  # tp=3, pp=2, dp=2
        mask = [True, False, True]  # tp-dp group
        
        result = generate_masked_orthogonal_rank_groups(world_size, parallel_size, mask)
        
        # Expected result: 2 groups (since pp_size=2)
        self.assertEqual(len(result), 2)
        
        # Each group should have 6 ranks (3*2)
        for group in result:
            self.assertEqual(len(group), 6)


class TestRankGenerator(unittest.TestCase):
    def setUp(self):
        # Create a basic RankGenerator instance for testing
        self.tp = 2
        self.sp = 1  # Set to 1 to simplify testing
        self.pp = 2
        self.cfg = 1  # Set to 1 to simplify testing
        self.dp = 2
        self.order = "tp-sp-pp-cfg-dp"
        
        self.rank_generator = RankGenerator(
            tp=self.tp,
            sp=self.sp,
            pp=self.pp,
            cfg=self.cfg,
            dp=self.dp,
            order=self.order
        )
    
    def test_init(self):
        """Test RankGenerator initialization"""
        # Check that attributes are correctly set
        self.assertEqual(self.rank_generator.tp, self.tp)
        self.assertEqual(self.rank_generator.sp, self.sp)
        self.assertEqual(self.rank_generator.pp, self.pp)
        self.assertEqual(self.rank_generator.cfg, self.cfg)
        self.assertEqual(self.rank_generator.dp, self.dp)
        self.assertEqual(self.rank_generator.order, self.order)
        
        # Check world size calculation
        expected_world_size = self.tp * self.sp * self.pp * self.cfg * self.dp
        self.assertEqual(self.rank_generator.world_size, expected_world_size)
    
    def test_get_mask(self):
        """Test get_mask method"""
        # Test with single token
        mask = self.rank_generator.get_mask(self.order, "tp")
        expected_mask = [True, False, False, False, False]
        self.assertEqual(mask, expected_mask)
        
        # Test with multiple tokens
        mask = self.rank_generator.get_mask(self.order, "tp-dp")
        expected_mask = [True, False, False, False, True]
        self.assertEqual(mask, expected_mask)
        
        # Test with all tokens
        mask = self.rank_generator.get_mask(self.order, "tp-sp-pp-cfg-dp")
        expected_mask = [True, True, True, True, True]
        self.assertEqual(mask, expected_mask)
    
    def test_get_ranks(self):
        """Test get_ranks method"""
        # Test getting tp ranks
        tp_ranks = self.rank_generator.get_ranks("tp")
        expected_world_size = self.tp * self.sp * self.pp * self.cfg * self.dp
        expected_num_groups = expected_world_size // self.tp
        self.assertEqual(len(tp_ranks), expected_num_groups)
        
        # Each group should have tp_size ranks
        for group in tp_ranks:
            self.assertEqual(len(group), self.tp)
        
        # Test getting dp ranks
        dp_ranks = self.rank_generator.get_ranks("dp")
        expected_num_groups = expected_world_size // self.dp
        self.assertEqual(len(dp_ranks), expected_num_groups)
        
        # Each group should have dp_size ranks
        for group in dp_ranks:
            self.assertEqual(len(group), self.dp)
        
        # Test getting tp-dp ranks
        tp_dp_ranks = self.rank_generator.get_ranks("tp-dp")
        tp_dp_size = self.tp * self.dp
        expected_num_groups = expected_world_size // tp_dp_size
        self.assertEqual(len(tp_dp_ranks), expected_num_groups)
        
        # Each group should have tp_dp_size ranks
        for group in tp_dp_ranks:
            self.assertEqual(len(group), tp_dp_size)
    
    def test_get_ranks_with_offset(self):
        """Test get_ranks method with rank_offset"""
        rank_offset = 10
        rank_generator_with_offset = RankGenerator(
            tp=self.tp,
            sp=self.sp,
            pp=self.pp,
            cfg=self.cfg,
            dp=self.dp,
            order=self.order,
            rank_offset=rank_offset
        )
        
        # Get ranks and check they have the offset
        tp_ranks = rank_generator_with_offset.get_ranks("tp")
        for group in tp_ranks:
            for rank in group:
                self.assertGreaterEqual(rank, rank_offset)
    
    def test_invalid_order(self):
        """Test initialization with invalid order"""
        # Test with missing parallel type that has size > 1
        with self.assertRaises(RuntimeError):
            RankGenerator(
                tp=2,
                sp=1,
                pp=2,
                cfg=1,
                dp=2,
                order="tp-pp"  # Missing dp which has size=2
            )
    
    def test_different_orders(self):
        """Test with different parallel orders"""
        # Test with different order
        different_order = "dp-pp-tp"
        rank_generator = RankGenerator(
            tp=self.tp,
            sp=self.sp,
            pp=self.pp,
            cfg=self.cfg,
            dp=self.dp,
            order=different_order
        )
        
        self.assertEqual(rank_generator.order, different_order)
        
        # Test that get_ranks still works correctly
        tp_ranks = rank_generator.get_ranks("tp")
        expected_world_size = self.tp * self.sp * self.pp * self.cfg * self.dp
        expected_num_groups = expected_world_size // self.tp
        self.assertEqual(len(tp_ranks), expected_num_groups)


if __name__ == "__main__":
    unittest.main()
