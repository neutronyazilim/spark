//! Spark-native quantization research. Experimental formats are not implicitly
//! substituted for an existing inference format.
pub mod analysis;
pub mod budget;
pub mod container;
pub mod sq0_8;
pub mod validation;
pub mod vector;
pub mod vector_archive;
pub mod calibration;
pub mod reconstruction;
