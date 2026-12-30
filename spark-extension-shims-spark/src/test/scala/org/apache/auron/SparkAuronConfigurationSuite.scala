/*
 * Licensed to the Apache Software Foundation (ASF) under one or more
 * contributor license agreements.  See the NOTICE file distributed with
 * this work for additional information regarding copyright ownership.
 * The ASF licenses this file to You under the Apache License, Version 2.0
 * (the "License"); you may not use this file except in compliance with
 * the License.  You may obtain a copy of the License at
 *
 *    http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.apache.auron

import org.apache.spark.SparkFunSuite

import org.apache.auron.spark.configuration.SparkAuronConfiguration

class SparkAuronConfigurationSuite extends SparkFunSuite {

  test("compression codec validation") {
    val options = Seq(
      SparkAuronConfiguration.SPARK_IO_COMPRESSION_CODEC,
      SparkAuronConfiguration.SPILL_COMPRESSION_CODEC)

    val validCodecs = Seq(
      "lz4",
      "LZ4",
      "zstd",
      "ZStd",
      "snappy",
      "SNAPPY",
      "org.apache.spark.io.LZ4CompressionCodec",
      "org.apache.spark.io.ZStdCompressionCodec",
      "org.apache.spark.io.SnappyCompressionCodec")

    val invalidCodecs = Seq("", " lz4 ", "gzip", "lzf", "org.apache.spark.io.lz4compressioncodec")

    for (option <- options) {
      validCodecs.foreach(c => assert(!option.validate(c).isPresent, s"${option.key}: $c"))
      invalidCodecs.foreach(c => assert(option.validate(c).isPresent, s"${option.key}: $c"))
    }
  }
}
